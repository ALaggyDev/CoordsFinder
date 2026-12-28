// Unified GPU search kernel. Every block is lowered to compact 16-byte entries:
//   - weighted-only searches use untagged raw filters for the fastest loop,
//   - mixed searches use tagged entries with a group-end bit for shared block errors.
// Rust specializes height range, error budget, and texture algorithm per plan.

struct GpuFilter {
    values: vec4<i32>,
}

struct GpuBoundary {
    values: array<i32, 16>,
}

struct SearchResult {
    x: i32,
    y: i32,
    z: i32,
    mismatches: i32,
    direction: i32,
}

struct SearchParams {
    start_x: u32,
    start_z: u32,
    x_span: u32,
    z_span: u32,
    direction: u32,
    count: u32,
}

@group(0) @binding(0) var<uniform> params: SearchParams;
@group(0) @binding(1) var<storage, read> filters: array<GpuFilter>;
@group(0) @binding(2) var<storage, read> boundary: GpuBoundary;
@group(0) @binding(3) var<storage, read_write> results: array<SearchResult>;
// counters[0] is the number of matches; counters[1] is the overflow flag.
@group(0) @binding(4) var<storage, read_write> counters: array<atomic<u32>>;

const JAVA_MULTIPLIER: u64 = 0x5deece66dlu;
const JAVA_MASK: u64 = 0xfffffffffffflu;
const SODIUM_PHI: u64 = 0x9e3779b97f4a7c15lu;
const GOLDEN_RATIO: u64 = 0x9e3779b97f4a7c15lu;
const SILVER_RATIO: u64 = 0x6a09e667f3bcc909lu;
const RESULT_CAPACITY: u32 = 262144u;
const GROUP_END: u32 = 1u << 28u;
override TEXTURE_ALGORITHM: u32 = 0u;
override ERROR_TOLERANCE: u32 = 0u;
override Y_START: i32 = 0i;
override Y_SPAN: u32 = 1u;

fn coord_seed_legacy(x: i32, y: i32, z: i32) -> i32 {
    var seed = x * 3129871i ^ z * 116129781i ^ y;
    seed = seed * (seed * 42317861i + 11i);
    return seed >> 16u;
}

fn coord_seed(x: i32, y: i32, z: i32) -> i64 {
    var seed = i64(x * 3129871i) ^ i64(z) * 116129781li ^ i64(y);
    seed = seed * (seed * 42317861li + 11li);
    return seed >> 16u;
}

fn coordinate_seed(x: u32, z: u32) -> u32 {
    var seed = x * 3129871u ^ z * 116129781u;
    seed = seed * seed * 42317861u + seed * 11u;
    return seed;
}

struct OffsetRng {
    low: u64,
    high: u64,
}

fn bedrock_offset_roll(rng: ptr<function, OffsetRng>) -> u32 {
    let low = (*rng).low;
    let high = (*rng).high ^ low;
    let sum = low + (*rng).high;
    (*rng).low = ((low << 49u) | (low >> 15u)) ^ high ^ (high << 21u);
    (*rng).high = (high << 28u) | (high >> 36u);
    return u32((((sum << 17u) | (sum >> 47u)) + low) >> 60u);
}

fn bedrock_offset_seed(x: i32, z: i32) -> u32 {
    let coord = i64(x) * 3129871li ^ i64(z) * 116129781li;
    let mixed = (coord * (coord * 42317861li + 11li)) >> 16u;
    let seed = bitcast<u64>(i64(bitcast<i32>(u32(mixed)))) ^ SILVER_RATIO;
    var rng = OffsetRng(stafford_mix13(seed), stafford_mix13(seed + GOLDEN_RATIO));
    let code_x = bedrock_offset_roll(&rng);
    let code_y = bedrock_offset_roll(&rng);
    let code_z = bedrock_offset_roll(&rng);
    return (code_x << 16u) | (code_y << 20u) | (code_z << 24u);
}

fn absolute_modulo_16(value: i32) -> u32 {
    let magnitude = select(value, 0i - value, value < 0i);
    return u32(magnitude) & 15u;
}

fn stafford_mix13(input: u64) -> u64 {
    var value = (input ^ (input >> 30u)) * 0xbf58476d1ce4e5b9lu;
    value = (value ^ (value >> 27u)) * 0x94d049bb133111eblu;
    return value ^ (value >> 31u);
}

fn java_next_long(seed_input: i64) -> i32 {
    let seed = (u64(seed_input) ^ JAVA_MULTIPLIER) & JAVA_MASK;
    return i32((seed * 0xbb20b4600a69lu + 0x40942de6balu) >> 16u);
}

fn java_next_int_16(seed_input: i64) -> u32 {
    var seed = (u64(seed_input) ^ JAVA_MULTIPLIER) & JAVA_MASK;
    seed = (seed * JAVA_MULTIPLIER + 11lu) & JAVA_MASK;
    return u32(seed >> 44u);
}

fn murmurhash3(seed_input: u64) -> i32 {
    var seed = seed_input;
    seed = seed ^ (seed >> 33u);
    seed = seed * 0xff51afd7ed558ccdlu;
    seed = seed ^ (seed >> 33u);
    seed = seed * 0xc4ceb9fe1a85ec53lu;
    seed = seed ^ (seed >> 33u);
    let first = stafford_mix13(seed + SODIUM_PHI);
    let second = stafford_mix13(seed + SODIUM_PHI + SODIUM_PHI);
    return i32(first + second);
}

fn xoroshiro(seed_input: u64) -> i32 {
    var low = seed_input ^ 7640891576956012809lu;
    var high = low + u64(-7046029254386353131li);
    low = stafford_mix13(low);
    high = stafford_mix13(high);
    let sum = low + high;
    return i32(((sum << 17u) | (sum >> 47u)) + low);
}

fn overworld_roll(rng_low: u64, rng_high: u64, x: i32, y: i32, z: i32) -> u32 {
    var low = rng_low ^ bitcast<u64>(coord_seed(x, y, z));
    var high = rng_high;
    if (low | high) == 0lu {
        low = GOLDEN_RATIO;
        high = SILVER_RATIO;
    }
    let sum = low + high;
    let output = ((sum << 17u) | (sum >> 47u)) + low;
    return u32(output >> 40u);
}

fn nether_roll(seed_state: u64, x: i32, y: i32, z: i32) -> u32 {
    let coord = bitcast<u64>(coord_seed(x, y, z));
    var state = (seed_state ^ coord) & JAVA_MASK;
    state = (state * JAVA_MULTIPLIER + 11lu) & JAVA_MASK;
    return u32(state >> 24u);
}

fn texture_variant(algorithm: u32, x: i32, y: i32, z: i32) -> u32 {
    // Keep this mapping synchronized with TextureAlgorithm's repr in Rust.
    if algorithm == 5u {
        let seed = u32(z) * 0x6ebfff5u ^ u32(x) * 0x2fc20fu ^ u32(y);
        let mixed = (seed * 0x285b825u + 11u) * seed;
        return (mixed >> 24u) & 3u;
    }
    if algorithm == 0u {
        return absolute_modulo_16(coord_seed_legacy(x, y, z));
    }
    let seed = coord_seed(x, y, z);
    if algorithm == 1u {
        return absolute_modulo_16(java_next_long(seed));
    }
    if algorithm == 2u {
        return java_next_int_16(seed);
    }
    if algorithm == 3u {
        return absolute_modulo_16(murmurhash3(u64(seed)));
    }
    return absolute_modulo_16(xoroshiro(u64(seed)));
}

fn gradient_mismatch(filled: bool, x: i32, y: i32, z: i32) -> bool {
    let layer_start = boundary.values[0];
    let layer_end = boundary.values[1];
    let transition_start = boundary.values[2];
    let transition_end = boundary.values[3];
    if y < layer_start || y >= layer_end {
        return true;
    }
    let flags = bitcast<u32>(boundary.values[15]);
    let ceiling = (flags & 2u) != 0u;
    var roll_filled = true;
    if y <= transition_start {
        roll_filled = !ceiling;
    } else if y >= transition_end {
        roll_filled = ceiling;
    } else {
        let cutoff_index = u32(y - transition_start - 1i);
        let cutoff = bitcast<u32>(boundary.values[4u + cutoff_index]);
        var roll = 0u;
        if (flags & 1u) != 0u {
            let seed_state = u64(bitcast<u32>(boundary.values[11]))
                | (u64(bitcast<u32>(boundary.values[12])) << 32u);
            roll = nether_roll(seed_state, x, y, z);
        } else {
            let low = u64(bitcast<u32>(boundary.values[11]))
                | (u64(bitcast<u32>(boundary.values[12])) << 32u);
            let high = u64(bitcast<u32>(boundary.values[13]))
                | (u64(bitcast<u32>(boundary.values[14])) << 32u);
            roll = overworld_roll(low, high, x, y, z);
        }
        if ceiling {
            roll_filled = roll >= cutoff;
        } else {
            roll_filled = roll < cutoff;
        }
    }
    return roll_filled != filled;
}

// Fast path for searches whose blocks are all untagged weighted texture filters.
@compute @workgroup_size(16, 1, 16)
fn search_weighted(@builtin(global_invocation_id) id: vec3<u32>) {
    let x_span = params.x_span;
    let z_span = params.z_span;
    let y_base = id.y * 32u;
    if id.x >= x_span || id.z >= z_span || y_base >= Y_SPAN {
        return;
    }

    let x = bitcast<i32>(params.start_x) + i32(id.x);
    let z = bitcast<i32>(params.start_z) + i32(id.z);
    var y = Y_START + i32(y_base);
    let y_end = Y_START + i32(min(y_base + 32u, Y_SPAN));
    var filter_index = 0u;
    var mismatches = 0u;
    while y < y_end {
        let sample = filters[filter_index];
        let accepted_indices = bitcast<u32>(sample.values.w);
        let variant = texture_variant(
            TEXTURE_ALGORITHM,
            x + sample.values.x,
            y + sample.values.y,
            z + sample.values.z,
        );
        let mismatch = (accepted_indices & (1u << variant)) == 0u;
        if ERROR_TOLERANCE == 0u {
            if mismatch {
                y++;
                filter_index = 0u;
            } else {
                filter_index++;
                if filter_index == params.count {
                    let result_index = atomicAdd(&counters[0], 1u);
                    if result_index < RESULT_CAPACITY {
                        results[result_index] = SearchResult(x, y, z, 0, bitcast<i32>(params.direction));
                    } else {
                        atomicStore(&counters[1], 1u);
                    }
                    y++;
                    filter_index = 0u;
                }
            }
        } else {
            if mismatch {
                mismatches++;
            }
            filter_index++;
            if mismatches > ERROR_TOLERANCE {
                y++;
                filter_index = 0u;
                mismatches = 0u;
            } else if filter_index == params.count {
                let result_index = atomicAdd(&counters[0], 1u);
                if result_index < RESULT_CAPACITY {
                    results[result_index] = SearchResult(
                        x,
                        y,
                        z,
                        i32(mismatches),
                        bitcast<i32>(params.direction),
                    );
                } else {
                    atomicStore(&counters[1], 1u);
                }
                y++;
                filter_index = 0u;
                mismatches = 0u;
            }
        }
    }
}

// Tagged fast loop for mixed checks with one shared mismatch per block group.
@compute @workgroup_size(16, 1, 16)
fn search_mixed(@builtin(global_invocation_id) id: vec3<u32>) {
    let x_span = params.x_span;
    let z_span = params.z_span;
    let y_base = id.y * 32u;
    if id.x >= x_span || id.z >= z_span || y_base >= Y_SPAN {
        return;
    }

    let x = bitcast<i32>(params.start_x) + i32(id.x);
    let z = bitcast<i32>(params.start_z) + i32(id.z);
    var y = Y_START + i32(y_base);
    let y_end = Y_START + i32(min(y_base + 32u, Y_SPAN));
    var entry_index = 0u;
    var mismatches = 0u;
    var failed = false;
    while y < y_end {
        let entry = filters[entry_index];
        let tag = bitcast<u32>(entry.values.w);
        if !failed {
            let kind = tag >> 30u;
            if kind == 0u {
                let accepted = tag & 0xffffu;
                let variant = texture_variant(
                    TEXTURE_ALGORITHM,
                    x + entry.values.x,
                    y + entry.values.y,
                    z + entry.values.z,
                );
                failed = (accepted & (1u << variant)) == 0u;
            } else if kind == 1u {
                let sample_x = x + entry.values.x;
                let sample_z = z + entry.values.y;
                var seed = 0u;
                if (tag & (1u << 29u)) != 0u {
                    seed = bedrock_offset_seed(sample_x, sample_z);
                } else {
                    seed = coordinate_seed(bitcast<u32>(sample_x), bitcast<u32>(sample_z));
                }
                let packed = bitcast<u32>(entry.values.z);
                let mask_x = packed & 0xffffu;
                let mask_y = packed >> 16u;
                let mask_z = tag & 0xffffu;
                let accepted = (mask_x >> ((seed >> 16u) & 15u))
                    & (mask_y >> ((seed >> 20u) & 15u))
                    & (mask_z >> ((seed >> 24u) & 15u));
                failed = (accepted & 1u) == 0u;
            } else if kind == 2u {
                let filled = (tag & 1u) != 0u;
                failed = gradient_mismatch(
                    filled,
                    x + entry.values.x,
                    y + entry.values.y,
                    z + entry.values.z,
                );
            }
        }
        let group_end = (tag & GROUP_END) != 0u;
        entry_index++;
        if group_end {
            if failed {
                mismatches++;
                failed = false;
                if mismatches > ERROR_TOLERANCE {
                    y++;
                    entry_index = 0u;
                    mismatches = 0u;
                    continue;
                }
            }
        }
        if entry_index == params.count {
            let result_index = atomicAdd(&counters[0], 1u);
            if result_index < RESULT_CAPACITY {
                results[result_index] = SearchResult(
                    x,
                    y,
                    z,
                    i32(mismatches),
                    bitcast<i32>(params.direction),
                );
            } else {
                atomicStore(&counters[1], 1u);
            }
            y++;
            entry_index = 0u;
            mismatches = 0u;
            failed = false;
        }
    }
}
