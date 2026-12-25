use coordsfinder::backend::cpu::CpuScanner;
use coordsfinder::search::{InputFormat, Search};
use coordsfinder::types::Match;

fn matches(search: &Search) -> Vec<Match> {
    let mut found = Vec::new();
    search
        .scan_cpu(
            &CpuScanner::new(2).unwrap(),
            |batch| found.extend_from_slice(batch),
            |_, _| {},
            || false,
        )
        .unwrap();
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
    assert!(search.gpu_plan().is_ok());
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
    assert!(search.gpu_plan().is_err());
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
gradient_rule = "java/overworld-v3"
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
fn rules_work_together_and_share_one_error_per_block() {
    let input = r#"
schema = 2
[game]
edition = "java"
game_version = "1.21.11"
texture_rule = "java/vanilla-v3"
offset_rule = "java/block-offset-v1"
gradient_rule = "java/overworld-v3"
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
        &input.replace("max_errors = 1", "max_errors = 0"),
        "combined.toml",
    )
    .unwrap();
    assert_eq!(strict.lift_work_items(), Some(1));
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
