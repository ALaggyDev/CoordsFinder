use coordsfinder::backend::cpu::CpuScanner;
use coordsfinder::config::IntRange;
use coordsfinder::search::{InputFormat, Search, plan::PlanSummary};
use coordsfinder::types::Match;

fn matches(search: &Search) -> Vec<Match> {
    let mut found = Vec::new();
    let mut completed = 0;
    let plan = search.prepare_cpu().unwrap();
    plan.scan(
        &CpuScanner::new(2).unwrap(),
        |batch| found.extend_from_slice(batch),
        |_, work_items| completed = work_items,
        || false,
    );
    assert_eq!(completed, plan.summary().total_items());
    found
}

#[test]
fn bedrock_faces_share_a_rotation_and_respect_heading() {
    let search = Search::parse(
        r#"
schema = 2
[game]
edition = "bedrock"
game_version = "26.71"
texture_rule = "bedrock/isotropic-v1"
[search]
x_range = [1, 2]
y_range = [2, 3]
z_range = [3, 4]
headings = [0, 90, 180, 270]
[[faces]]
pos = [0, 0, 0]
block = "minecraft:netherrack"
face = "up"
turn = 0
mirror = false
[[faces]]
pos = [0, 0, 0]
block = "minecraft:netherrack"
face = "north"
turn = 90
mirror = false
"#,
        "stdin",
    )
    .unwrap();
    assert_eq!(search.info().format, InputFormat::Toml);
    assert_eq!(
        search.prepare_gpu().unwrap().summary(),
        PlanSummary::Tiles {
            items: 4,
            candidates: 4,
            saturated: false
        }
    );
    assert_eq!(
        matches(&search),
        [Match {
            x: 1,
            y: 2,
            z: 3,
            direction: 90,
            mismatches: 0
        }]
    );
}

#[test]
fn bedrock_raw_rotation_ids_follow_rendering_turns() {
    let search = Search::parse(
        r#"
schema = 2
[game]
edition = "bedrock"
game_version = "26.71"
texture_rule = "bedrock/isotropic-v1"
[search]
x_range = [0, 1]
y_range = [0, 1]
z_range = [0, 1]
[[faces]]
pos = [0, 0, 1]
block = "minecraft:netherrack"
face = "up"
turn = 270
mirror = false
[[faces]]
pos = [0, 0, 2]
block = "minecraft:netherrack"
face = "up"
turn = 180
mirror = false
"#,
        "bedrock.toml",
    )
    .unwrap();
    assert_eq!(
        matches(&search),
        [Match {
            x: 0,
            y: 0,
            z: 0,
            direction: 0,
            mismatches: 0
        }]
    );
}

#[test]
fn gradient_matches_reference_overworld_bedrock_count() {
    // GPBPF's “single probabilistic block” validation vector.
    let search = Search::parse(
        r#"
schema = 2
[game]
edition = "java"
game_version = "1.21.11"
gradient_rule = "java/bedrock-floor-v3"
world_seed = 12345
[search]
x_range = [0, 40]
y_range = [-60, -59]
z_range = [0, 40]
[[gradients]]
pos = [0, 0, 0]
block = "minecraft:bedrock"
"#,
        "gradient.toml",
    )
    .unwrap();
    assert_eq!(matches(&search).len(), 355);
}

#[test]
fn bedrock_overworld_floor_matches_saved_fixture() {
    let search = Search::parse(
        include_str!("all_rules/bedrock-floor-1.toml"),
        "bedrock-floor-1.toml",
    )
    .unwrap();
    let mut found = matches(&search)
        .into_iter()
        .map(|m| (m.x, m.y, m.z))
        .collect::<Vec<_>>();
    found.sort_unstable();
    assert_eq!(
        found,
        [
            (-300, -60, 0),
            (-41, -60, -100),
            (172, -60, 72),
            (230, -60, -48)
        ]
    );
    assert!(search.prepare_gpu().err().unwrap().contains("CPU backend"));
}

#[test]
fn bedrock_nether_boundaries_match_saved_columns() {
    // Columns straddle both X and Z chunk boundaries in the generated world.
    let columns = [
        (0, 0, 2, 3),
        (1, 0, 2, 2),
        (0, 1, 5, 4),
        (15, 15, 5, 2),
        (16, 16, 2, 2),
        (17, 17, 5, 4),
        (15, -1, 2, 2),
        (16, -1, 3, 1),
        (-17, -17, 4, 1),
    ];
    for (rule, base, step) in [
        ("bedrock/nether-floor-v1", 0, 1),
        ("bedrock/nether-ceiling-v1", 127, -1),
    ] {
        let gradients = columns
            .iter()
            .flat_map(|&(x, z, floor, ceiling)| {
                let thickness = if step == 1 { floor } else { ceiling };
                (0..5).map(move |depth| {
                    let dy = step * depth;
                    let material = if depth < thickness {
                        "bedrock"
                    } else {
                        "netherrack"
                    };
                    format!(r#"{{ pos = [{x}, {dy}, {z}], block = "minecraft:{material}" }}"#)
                })
            })
            .collect::<Vec<_>>()
            .join(",\n");
        let input = format!(
            r#"
schema = 2
gradients = [
{gradients}
]
[game]
edition = "bedrock"
game_version = "26.71"
gradient_rule = "{rule}"
[search]
x_range = [-4, 5]
y_range = [{}, {}]
z_range = [-4, 5]
headings = [0, 90, 180, 270]
"#,
            base - 2,
            base + 3
        );
        let search = Search::parse(&input, "nether-boundary.toml").unwrap();
        assert_eq!(
            matches(&search),
            [Match {
                x: 0,
                y: base,
                z: 0,
                direction: 0,
                mismatches: 0,
            }]
        );
    }
}

#[test]
fn java_nether_gradients_match_legacy_reference_counts() {
    for (rule, start, expected) in [
        ("java/nether-floor-v1", 0, &[1600, 1259, 936, 633, 322][..]),
        ("java/nether-ceiling-v1", 123, &[331, 622, 959, 1302, 1600]),
    ] {
        let end = start + expected.len() as i32;
        let input = format!(
            r#"
schema = 2
[game]
edition = "java"
game_version = "1.21.11"
gradient_rule = "{rule}"
world_seed = 12345
[search]
x_range = [0, 40]
y_range = [{start}, {end}]
z_range = [0, 40]
[[gradients]]
pos = [0, 0, 0]
block = "minecraft:bedrock"
"#
        );
        let search = Search::parse(&input, "nether-gradient.toml").unwrap();
        let mut counts = vec![0; expected.len()];
        for found in matches(&search) {
            counts[(found.y - start) as usize] += 1;
        }
        assert_eq!(counts, expected, "{rule}");

        let inverse = input.replace("minecraft:bedrock", "minecraft:netherrack");
        let search = Search::parse(&inverse, "nether-gradient.toml").unwrap();
        let mut counts = vec![0; expected.len()];
        for found in matches(&search) {
            counts[(found.y - start) as usize] += 1;
        }
        let inverted: Vec<i32> = expected.iter().map(|count| 1600 - count).collect();
        assert_eq!(counts, inverted, "{rule} netherrack");
    }
}

#[test]
fn bedrock_deepslate_transition_matches_generated_columns() {
    // Solid-base-terrain columns from worlds generated by BDS 1.21.10.21.
    // Stone variants (andesite, diorite, granite) occupy the stone side.
    let worlds: [(i64, &[(i32, i32, &str)]); 2] = [
        (
            0,
            &[
                (3, 4, "DDDDSDDDS"),
                (10, 10, "DDDDDDDSS"),
                (1, 1, "DDDDSSSSS"),
                (5, 3, "DDDDSSSSS"),
                (12, 3, "DDSSSSSSS"),
            ],
        ),
        (-1_234_567_890_123_456_789, &[(13, 14, "DDDSDDSDS")]),
    ];
    for (seed, columns) in worlds {
        for &(x, z, sequence) in columns {
            let gradients = sequence
                .chars()
                .enumerate()
                .map(|(y, material)| {
                    let block = if material == 'D' {
                        "deepslate"
                    } else {
                        "stone"
                    };
                    format!(r#"{{ pos = [0, {y}, 0], block = "minecraft:{block}" }}"#)
                })
                .collect::<Vec<_>>()
                .join(",\n");
            let input = format!(
                r#"
schema = 2
gradients = [
{gradients}
]
[game]
edition = "bedrock"
game_version = "1.21.10.21"
gradient_rule = "bedrock/deepslate-transition-v1"
world_seed = {seed}
[search]
x_range = [{x}, {}]
y_range = [0, 1]
z_range = [{z}, {}]
"#,
                x + 1,
                z + 1
            );
            let search = Search::parse(&input, "bedrock-deepslate.toml").unwrap();
            assert!(search.prepare_gpu().is_ok());
            assert_eq!(
                matches(&search),
                [Match {
                    x,
                    y: 0,
                    z,
                    direction: 0,
                    mismatches: 0,
                }],
                "seed {seed} column ({x}, {z})"
            );
        }
    }
}

#[test]
fn bedrock_deepslate_transition_requires_seed_and_materials() {
    let input = r#"
schema = 2
[game]
edition = "bedrock"
game_version = "1.21.10.21"
gradient_rule = "bedrock/deepslate-transition-v1"
world_seed = 0
[search]
x_range = [0, 1]
y_range = [0, 1]
z_range = [0, 1]
[[gradients]]
pos = [0, 0, 0]
block = "minecraft:deepslate"
"#;
    assert_eq!(
        matches(&Search::parse(input, "bedrock-deepslate.toml").unwrap()),
        [Match {
            x: 0,
            y: 0,
            z: 0,
            direction: 0,
            mismatches: 0,
        }]
    );

    let missing_seed = input.replace("world_seed = 0\n", "");
    let error = Search::parse(&missing_seed, "bedrock-deepslate.toml")
        .err()
        .unwrap();
    assert!(
        error.contains("world_seed") && error.contains("bedrock/deepslate-transition-v1"),
        "{error}"
    );

    for unsupported in ["bedrock", "andesite"] {
        let wrong = input.replace("minecraft:deepslate", &format!("minecraft:{unsupported}"));
        let error = Search::parse(&wrong, "bedrock-deepslate.toml")
            .err()
            .unwrap();
        assert!(
            error.contains(unsupported) && error.contains("outside the material set"),
            "{error}"
        );
    }
}

#[test]
fn gradient_height_limits_preserve_material_precedence() {
    for (rule, block, start, expected) in [
        (
            "java/bedrock-floor-v3",
            "bedrock",
            -65,
            &[0, 110, 98, 79, 63, 30, 0][..],
        ),
        (
            "java/bedrock-floor-v3",
            "deepslate",
            -65,
            &[0, 0, 12, 31, 47, 80, 110],
        ),
        (
            "java/deepslate-transition-v3",
            "deepslate",
            0,
            &[110, 95, 77, 60, 53, 50, 33, 22, 0],
        ),
        (
            "java/deepslate-transition-v3",
            "stone",
            0,
            &[0, 15, 33, 50, 57, 60, 77, 88, 110],
        ),
        ("java/deepslate-transition-v3", "stone", 319, &[110, 0]),
    ] {
        let end = start + expected.len() as i32;
        let input = format!(
            r#"
schema = 2
[game]
edition = "java"
game_version = "1.21.11"
gradient_rule = "{rule}"
world_seed = -104729
[search]
x_range = [-5, 6]
y_range = [{start}, {end}]
z_range = [-4, 6]
[[gradients]]
pos = [0, 0, 0]
block = "minecraft:{block}"
"#
        );
        let search = Search::parse(&input, "gradient.toml").unwrap();
        let mut counts = vec![0; expected.len()];
        for found in matches(&search) {
            counts[(found.y - start) as usize] += 1;
        }
        assert_eq!(counts, expected, "{block}, starting at Y={start}");
    }
}

#[test]
fn explicit_gradient_rules_select_one_deepslate_boundary() {
    let input = r#"
schema = 2
[game]
edition = "java"
game_version = "1.21.11"
gradient_rule = "java/bedrock-floor-v3"
world_seed = -104729
[search]
x_range = [-5, 6]
y_range = [-65, 9]
z_range = [-4, 6]
[[gradients]]
pos = [0, 0, 0]
block = "minecraft:deepslate"
"#;
    let floor = Search::parse(input, "floor.toml").unwrap();
    let floor_matches = matches(&floor);
    assert!(
        floor_matches
            .iter()
            .all(|found| (-63..=0).contains(&found.y))
    );
    assert_eq!(
        floor_matches.iter().filter(|found| found.y == -62).count(),
        31
    );

    let transition = input.replace("java/bedrock-floor-v3", "java/deepslate-transition-v3");
    let search = Search::parse(&transition, "transition.toml").unwrap();
    let transition_matches = matches(&search);
    assert!(
        transition_matches
            .iter()
            .all(|found| (-59..=7).contains(&found.y))
    );
    assert_eq!(
        transition_matches
            .iter()
            .filter(|found| found.y == 3)
            .count(),
        60
    );

    for (config, unsupported) in [(input, "stone"), (transition.as_str(), "bedrock")] {
        let wrong_material =
            config.replace("minecraft:deepslate", &format!("minecraft:{unsupported}"));
        let error = Search::parse(&wrong_material, "gradient.toml")
            .err()
            .unwrap();
        assert!(
            error.contains(unsupported) && error.contains("outside the material set"),
            "{error}"
        );
    }
}

#[test]
fn gradient_observations_use_relative_y_and_prune_feasible_height_range() {
    let input = r#"
schema = 2
[game]
edition = "java"
game_version = "1.21.11"
gradient_rule = "java/bedrock-floor-v3"
world_seed = 12345
[search]
x_range = [0, 1]
y_range = [-100, 100]
z_range = [0, 1]
[[gradients]]
pos = [0, 3, 0]
block = "minecraft:bedrock"
"#;
    let search = Search::parse(input, "gradient.toml").unwrap();
    assert_eq!(
        search.settings().y_range,
        IntRange {
            start: -67,
            end: -62
        }
    );

    let shorthand = input
        .replace("pos = [0, 3, 0]", "pos = [0, 0, 0]")
        .replace("y_range = [-100, 100]", "y_range = -64");
    let search = Search::parse(&shorthand, "gradient.toml").unwrap();
    assert_eq!(
        search.settings().y_range,
        IntRange {
            start: -64,
            end: -63
        }
    );

    let impossible = input.replace("y_range = [-100, 100]", "y_range = [10, 20]");
    let error = Search::parse(&impossible, "gradient.toml").err().unwrap();
    assert!(error.contains("do not match any Y"), "{error}");
}

#[test]
fn offset_only_reports_one_error_for_conflicting_codes_at_one_block() {
    let input = r#"
schema = 2
[game]
edition = "java"
game_version = "1.21.11"
offset_rule = "java/block-offset-v1"
[search]
x_range = [0, 1]
z_range = [0, 1]
max_errors = 1
[[offsets]]
pos = [0, 3, 1]
block = "minecraft:pointed_dripstone"
codes = { x = 8 }
[[offsets]]
pos = [0, 3, 1]
block = "minecraft:pointed_dripstone"
codes = { x = 9 }
"#;
    let search = Search::parse(input, "offset.toml").unwrap();
    assert!(!search.info().resolves_height);
    assert_eq!(
        matches(&search),
        [Match {
            x: 0,
            y: 0,
            z: 0,
            direction: 0,
            mismatches: 1
        }]
    );
    let different_blocks = input.replacen("pos = [0, 3, 1]", "pos = [0, 4, 1]", 1);
    let search = Search::parse(&different_blocks, "offset.toml").unwrap();
    assert!(matches(&search).is_empty());
}

#[test]
fn rules_work_together_and_share_one_error_per_block() {
    let input = r#"
schema = 2
[game]
edition = "java"
game_version = "1.21.11"
texture_rule = "java/vanilla-v3"
offset_rule = "java/block-offset-v1"
gradient_rule = "java/bedrock-floor-v3"
world_seed = 12345
[search]
x_range = [0, 1]
y_range = [-59, -58]
z_range = [0, 1]
max_errors = 1
[[faces]]
pos = [0, 0, 0]
block = "minecraft:bedrock"
face = "north"
turn = 90
mirror = false
[[gradients]]
pos = [0, 0, 0]
block = "minecraft:bedrock"
[[offsets]]
pos = [0, 0, 1]
block = "minecraft:pointed_dripstone"
codes = { x = 2, z = 10 }
"#;
    let tolerant = Search::parse(input, "combined.toml").unwrap();
    assert_eq!(tolerant.lift_work_items(), None);
    assert_eq!(
        tolerant.prepare_cpu().unwrap().summary(),
        PlanSummary::Tiles {
            items: 1,
            candidates: 1,
            saturated: false
        }
    );
    assert_eq!(
        matches(&tolerant),
        [Match {
            x: 0,
            y: -59,
            z: 0,
            direction: 0,
            mismatches: 1
        }]
    );

    let strict = Search::parse(
        &input
            .replace("max_errors = 1", "max_errors = 0")
            .replace("y_range = [-59, -58]", "y_range = [-60, -59]"),
        "combined.toml",
    )
    .unwrap();
    assert_eq!(strict.lift_work_items(), Some(1));
    assert_eq!(
        strict.prepare_cpu().unwrap().summary(),
        PlanSummary::OffsetPrefixes { items: 1 }
    );
    assert!(matches(&strict).is_empty());
}

#[test]
fn example_combines_rotations_and_exact_offsets() {
    let search = Search::parse(include_str!("../examples/v2.toml"), "stdin").unwrap();
    assert!(search.lift_work_items().is_some());
    assert!(matches(&search).contains(&Match {
        x: 0,
        y: 0,
        z: 0,
        direction: 0,
        mismatches: 0
    }));
}

#[test]
fn sodium_uses_built_in_model_order_and_mirror() {
    // The Sodium-2 reference sampler selects model 3 at (17, -4, -31).
    let search = Search::parse(
        r#"
schema = 2
[game]
edition = "java"
game_version = "1.19.3"
texture_rule = "sodium/weighted-v2"
[search]
x_range = [17, 18]
y_range = [-4, -3]
z_range = [-31, -30]
[[faces]]
pos = [0, 0, 0]
block = "minecraft:stone"
face = "up"
turn = 180
mirror = true
"#,
        "stone.toml",
    )
    .unwrap();
    assert_eq!(
        matches(&search),
        [Match {
            x: 17,
            y: -4,
            z: -31,
            direction: 0,
            mismatches: 0
        }]
    );
}

#[test]
fn face_schema_rejects_removed_fields() {
    let input = include_str!("../examples/v2.toml")
        .replace("mirror = false", "mirror = false\nvariants = []");
    let error = Search::parse(&input, "removed-field.toml").err().unwrap();
    assert!(
        error.contains("unknown field") && error.contains("variants"),
        "{error}"
    );
}
