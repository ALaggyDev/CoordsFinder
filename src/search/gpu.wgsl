// Generic GPU search kernel. Rust specializes the height range once per plan
// and dispatches one X/Z plan tile at a time. Each invocation scans up to 32 Y
// coordinates for one X/Z coordinate.

struct GpuCheck {
    kind: u32,
    values: array<i32, 16>,
}

struct GpuBlock {
    x: i32,
    y: i32,
    z: i32,
    start: u32,
    len: u32,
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
    block_count: u32,
}

@group(0) @binding(0) var<uniform> params: SearchParams;
@group(0) @binding(1) var<storage, read> blocks: array<GpuBlock>;
@group(0) @binding(2) var<storage, read> checks: array<GpuCheck>;
@group(0) @binding(3) var<storage, read_write> results: array<SearchResult>;
// counters[0] is the number of matches; counters[1] is the overflow flag.
@group(0) @binding(4) var<storage, read_write> counters: array<atomic<u32>>;

const JAVA_MULTIPLIER: u64 = 0x5deece66dlu;
const JAVA_MASK: u64 = 0xfffffffffffflu;
const SODIUM_PHI: u64 = 0x9e3779b97f4a7c15lu;
const GOLDEN_RATIO: u64 = 0x9e3779b97f4a7c15lu;
const SILVER_RATIO: u64 = 0x6a09e667f3bcc909lu;
const RESULT_CAPACITY: u32 = 262144u;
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

fn texture_variant(algorithm: u32, x: i32, y: i32, z: i32) -> u32 {
    // Keep this mapping synchronized with TextureAlgorithm's repr in Rust.
    if algorithm == 5u {
        let seed = u32(z) * 0x6ebfff5u ^ u32(x) * 0x2fc20fu ^ u32(y);
        let mixed = (seed * 0x285b825u + 11u) * seed;
        let rotation = (mixed >> 24u) & 3u;
        return rotation ^ (rotation >> 1u);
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

fn check_texture(check: GpuCheck, x: i32, y: i32, z: i32) -> bool {
    let algorithm = bitcast<u32>(check.values[0]);
    let accepted = bitcast<u32>(check.values[1]);
    let variant = texture_variant(algorithm, x, y, z);
    return (accepted & (1u << variant)) != 0u;
}

fn check_offset(check: GpuCheck, x: i32, z: i32) -> bool {
    let seed = coordinate_seed(bitcast<u32>(x), bitcast<u32>(z));
    let mask_x = bitcast<u32>(check.values[0]);
    let mask_y = bitcast<u32>(check.values[1]);
    let mask_z = bitcast<u32>(check.values[2]);
    let accepted = (mask_x >> ((seed >> 16u) & 15u))
        & (mask_y >> ((seed >> 20u) & 15u))
        & (mask_z >> ((seed >> 24u) & 15u));
    return (accepted & 1u) != 0u;
}

fn check_gradient(check: GpuCheck, x: i32, y: i32, z: i32) -> bool {
    let filled = check.values[0] != 0;
    let layer_start = check.values[1];
    let layer_end = check.values[2];
    let transition_start = check.values[3];
    let transition_end = check.values[4];
    if y < layer_start || y >= layer_end {
        return false;
    }
    var roll_filled = true;
    if y >= transition_end {
        roll_filled = false;
    } else if y > transition_start {
        let index = u32(y - transition_start - 1i);
        let cutoff = bitcast<u32>(check.values[5u + index]);
        let low = u64(bitcast<u32>(check.values[12]))
            | (u64(bitcast<u32>(check.values[13])) << 32u);
        let high = u64(bitcast<u32>(check.values[14]))
            | (u64(bitcast<u32>(check.values[15])) << 32u);
        roll_filled = overworld_roll(low, high, x, y, z) < cutoff;
    }
    return roll_filled == filled;
}

fn check_passes(check: GpuCheck, x: i32, y: i32, z: i32) -> bool {
    if check.kind == 0u {
        return check_texture(check, x, y, z);
    }
    if check.kind == 1u {
        return check_offset(check, x, z);
    }
    return check_gradient(check, x, y, z);
}

@compute @workgroup_size(16, 1, 16)
fn search(@builtin(global_invocation_id) id: vec3<u32>) {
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
    while y < y_end {
        var mismatches = 0u;
        var block_index = 0u;
        loop {
            if block_index >= params.block_count {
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
                break;
            }
            let block = blocks[block_index];
            let wx = x + block.x;
            let wy = y + block.y;
            let wz = z + block.z;
            var failed = false;
            var check_index = block.start;
            let check_end = block.start + block.len;
            loop {
                if check_index >= check_end {
                    break;
                }
                if !check_passes(checks[check_index], wx, wy, wz) {
                    failed = true;
                    break;
                }
                check_index++;
            }
            if failed {
                mismatches++;
                if mismatches > ERROR_TOLERANCE {
                    break;
                }
            }
            block_index++;
        }
        y++;
    }
}
