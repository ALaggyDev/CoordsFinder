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
fn optifine_json_uses_world_face_and_xyz_with_java_overflow() {
    // Reference random indices at (1234, -54, -75): up=0, north=4, east=6.
    let search = Search::parse(r#"{
      "schema": 2,
      "game": { "edition": "java", "game_version": "1.21.4", "texture_rule": "optifine/natural-v1" },
      "search": { "x_range": [0, 1], "y_range": [0, 1], "z_range": [0, 1], "headings": [90] },
      "faces": [
        { "pos": [-75, -54, -1234], "block": "minecraft:netherrack", "face": "north", "turn": 180, "mirror": true },
        { "pos": [-75, -54, -1234], "block": "minecraft:netherrack", "face": "west", "turn": 0, "mirror": true },
        { "pos": [-75, -54, -1234], "block": "minecraft:netherrack", "face": "up", "turn": 270, "mirror": false }
      ]
    }"#, "stdin").unwrap();
    assert_eq!(search.info().format, InputFormat::Json);
    assert!(search.gpu_plan().is_ok());
    assert_eq!(
        matches(&search),
        [Match {
            x: 0,
            y: 0,
            z: 0,
            direction: 90,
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
fn optifine_selects_different_defaults_for_bark_and_log_ends() {
    // At the origin, up has index 6 (4F) and north has index 7 (F).
    let input = r#"
schema = 2
[game]
edition = "java"
game_version = "1.21.4"
texture_rule = "optifine/natural-v1"
[search]
x_range = [0, 1]
y_range = [0, 1]
z_range = [0, 1]
[[faces]]
pos = [0, 0, 0]
block = "minecraft:birch_log"
face = "up"
turn = 180
mirror = true
[[faces]]
pos = [0, 0, 0]
block = "minecraft:birch_log"
face = "north"
turn = 0
mirror = true
"#;
    let search = Search::parse(input, "birch.toml").unwrap();
    assert_eq!(matches(&search).len(), 1);

    let unknown = input.replace("minecraft:birch_log", "pack:birch_log");
    let error = Search::parse(&unknown, "birch.toml").err().unwrap();
    assert!(error.contains("no built-in OptiFine Natural Textures setting"));
}

#[test]
fn face_schema_rejects_removed_fields() {
    let input = include_str!("../examples/v2.toml");
    for (field, value) in [("natural", "\"4F\""), ("variants", "[]")] {
        let input = input.replace(
            "mirror = false",
            &format!("mirror = false\n{field} = {value}"),
        );
        let error = Search::parse(&input, "removed-field.toml").err().unwrap();
        assert!(
            error.contains("unknown field") && error.contains(field),
            "{error}"
        );
    }
}
