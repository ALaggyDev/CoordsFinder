# CoordsFinder schema v2

TOML and JSON use the same field names. Start with the runnable [TOML example](../examples/v2.toml) or print it with `coordsfinder --example`. Run `coordsfinder --validate SEARCH.toml` to see the resolved rules, bounds, and eligible backend plans.

## Game and search settings

| Field | Meaning |
| --- | --- |
| `schema` | Set to `2`. |
| `game.edition` | `java` or `bedrock`. |
| `game.game_version` | Minecraft version as a string. Select rules explicitly for that version. |
| `game.texture_rule` | Required when `faces` is present and nonempty. |
| `game.offset_rule` | Required when `offsets` is present and nonempty. |
| `game.gradient_rule` | Required when `gradients` is present and nonempty. |
| `game.world_seed` | Signed 64-bit world seed required by Java Overworld gradient rules. |
| `search.x_range`, `y_range`, `z_range` | Two integers `[start, end]`. The end is exclusive. `y_range` may also be a single integer `y`, equivalent to `[y, y + 1]`. An offset-only search may omit `y_range` and reports Y as `?`. |
| `search.headings` | Unique headings from `0`, `90`, `180`, `270`. Defaults to `[0]`. |
| `search.max_errors` | Maximum number of mismatching block positions, across all observation types. Defaults to `0`. |
| `search.order` | `linear` (default), `spiral`, or `reverse-spiral`. |
| `search.cpu_tile_size`, `gpu_tile_size` | Optional `[x, z]` tile dimensions. Default to `[128, 128]` and `[8192, 8192]`. |
| `search.verbose` | Set to `true` for progress after every work item. |

Each observation uses `pos = [x, y, z]` relative to one reference block and a namespaced `block` identifier. Observations of the same position use the same block name. One position consumes at most one error, even if several checks at that position fail.

Heading `0` uses screenshot-local coordinates as entered. Heading `90` maps `(x, z)` to `(-z, x)` and rotates local north to world east. Sides keep their in-plane angle. A 90° heading adds 90° to an up-face turn and subtracts it from a down-face turn. Horizontal offsets rotate with the positions.

## Faces

| Texture rule | Edition | Backend |
| --- | --- | --- |
| `java/vanilla-v1`, `java/vanilla-v2`, `java/vanilla-v3` | Java | CPU, wgpu |
| `sodium/weighted-v1`, `sodium/weighted-v2` | Java with Sodium | CPU, wgpu |
| `optifine/natural-v1` | Java with OptiFine | CPU |
| `bedrock/isotropic-v1` | Bedrock | CPU, wgpu |

Use `face = "up"`, `"down"`, `"north"`, `"south"`, `"east"`, or `"west"` and `turn = 0`, `90`, `180`, or `270`. Measure the clockwise turn from the reference texture while looking at the named face from outside the block. `mirror = true` means a horizontal flip of the reference texture before the turn. Omit `mirror` if you can observe the angle but cannot determine the flip. The Java and Sodium modes use the same version families as their [legacy algorithms](../README.md#algorithm).

Java and Sodium select built-in vanilla models by block ID, including dirt, netherrack, stone, and upright deepslate. [Minecraft model and UV data](https://mcasset.cloud/1.21.11/assets/minecraft/blockstates/stone.json)

OptiFine selects a built-in Natural Textures setting by block ID and face. For example, birch log bark can mirror, while its ends can rotate and mirror. The lookup uses canonical vanilla models, including upright logs, and requires a full-UV face with a fixed base orientation. Validation reports faces outside the built-in set. [OptiFine configuration reference](https://github.com/sp614x/optifine/blob/master/OptiFineDoc/doc/natural.properties)

For Bedrock, use faces configured as isotropic in the resource pack. `bedrock/isotropic-v1` uses the four-way coordinate rotation shared by those faces at a position.

## Offsets

Use `java/block-offset-v1` with `codes = { x = 2, z = 10 }`. Codes are Java seed nibbles in `0..=15`. Omit unobserved axes, including Y on blocks with horizontal-only offsets. Give at least one axis. Pointed dripstone and sulfur spikes use the clipped horizontal range, where `0` through `3` and `12` through `15` are equivalent within each group. [Java block offset calculation](https://minecraft.wiki/w/Block_offset)

With `max_errors = 0` and X/Z bounds within the Minecraft world border, the CPU can use bit lifting to find offset-compatible columns first. It then checks faces and gradients over the Y range. A nonzero error budget uses tiled scanning so an offset can fail within the same block budget as the other checks.

## Gradients

Choose the boundary visible in the screenshot once in `game.gradient_rule`. Each `[[gradients]]` row names the observed block and its relative position. The rule evaluates the observed block at the resulting absolute world Y, so gradient observations constrain the candidate origin Y. When `max_errors = 0`, the search Y range is narrowed automatically to heights compatible with the gradient observations.

| Rule | Materials | Randomized heights |
| --- | --- | --- |
| `java/bedrock-floor-v3` | `minecraft:bedrock` and `minecraft:deepslate` | Y = −63 through −60 |
| `java/deepslate-transition-v3` | `minecraft:deepslate` and `minecraft:stone` | Y = 1 through 7 |

At the bedrock floor, a deepslate observation means deepslate is visible where the bedrock rule leaves a gap. At the deepslate transition, it means the transition generated deepslate in place of stone. The rules also check the adjacent solid layers deterministically. Both use `game.world_seed` and assume solid base terrain. Caves, ores, structures, retrogen, and other surface overrides lie outside this model. [Minecraft Overworld surface rules](https://mcasset.cloud/1.21.11/data/minecraft/worldgen/noise_settings/overworld.json)

```json
{
  "schema": 2,
  "game": {
    "edition": "java",
    "game_version": "1.21.11",
    "gradient_rule": "java/bedrock-floor-v3",
    "world_seed": 12345
  },
  "search": {
    "x_range": [0, 40],
    "y_range": [-60, -59],
    "z_range": [0, 40]
  },
  "gradients": [{ "pos": [0, 0, 0], "block": "minecraft:bedrock" }]
}
```

Bedrock Edition currently supports texture observations. Weighted texture, offset, and gradient rules can use the CPU or wgpu backend, individually or combined. OptiFine Natural Textures use the CPU. `--backend auto` selects a compatible backend.
