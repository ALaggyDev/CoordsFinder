# CoordsFinder schema v2

TOML and JSON use the same field names. Start with the runnable [TOML example](../examples/v2.toml). Run `coordsfinder inspect SEARCH.toml` to see the resolved rules, bounds, and eligible backend plans.

## Game and search settings

| Field | Meaning |
| --- | --- |
| `schema` | Set to `2`. |
| `game.edition` | `java` or `bedrock`. |
| `game.game_version` | Minecraft version as a string. Select rules explicitly for that version. |
| `game.texture_rule` | Required when `faces` is present and nonempty. |
| `game.offset_rule` | Required when `offsets` is present and nonempty. |
| `game.gradient_rule` | Required when `gradients` is present and nonempty. |
| `game.world_seed` | Signed 64-bit world seed required by Java gradient rules and Bedrock's deepslate transition. |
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
| `bedrock/isotropic-v1` | Bedrock | CPU, wgpu |

Use `face = "up"`, `"down"`, `"north"`, `"south"`, `"east"`, or `"west"` and `turn = 0`, `90`, `180`, or `270`. Measure the clockwise turn from the reference texture while looking at the named face from outside the block. `mirror = true` means a horizontal flip of the reference texture before the turn. Omit `mirror` if you can observe the angle but cannot determine the flip. The Java and Sodium modes use the same version families as their [legacy algorithms](../README.md#algorithm).

Java and Sodium select built-in vanilla models by block ID, including dirt, netherrack, stone, and upright deepslate. [Minecraft model and UV data](https://mcasset.cloud/1.21.11/assets/minecraft/blockstates/stone.json)

For Bedrock, use faces configured as isotropic in the resource pack. `bedrock/isotropic-v1` uses the four-way coordinate rotation shared by those faces at a position.

## Offsets

Use `java/block-offset-v1` with `codes = { x = 2, z = 10 }`. Codes are Java seed nibbles in `0..=15`. Omit unobserved axes, including Y on blocks with horizontal-only offsets. Give at least one axis. Pointed dripstone and sulfur spikes use the clipped horizontal range, where `0` through `3` and `12` through `15` are equivalent within each group. [Java block offset calculation](https://minecraft.wiki/w/Block_offset)

Use `bedrock/block-offset-v1` for vanilla Bedrock Edition offsets. Codes run from 0 to 15 in order of increasing displacement. Code `c` selects `min + (max - min) * c / 15` on a displaced axis. Short grass, fern, and short and tall dry grass use `[-0.25, 0.25]` on X/Z and `[-0.2, 0]` on Y. Omit Y for horizontal-only blocks.

The community collision reference documents 16 distinct X/Z steps in `[-0.125, 0.125]` for pointed dripstone and sulfur spikes. Measure bamboo's displacement from its block-specific reference point. [Bedrock collision offset measurements](https://github.com/Acce5sDenied/MCBE_Parkour_wiki#block-offset)

Both offset rules use X/Z as their coordinate input. With `max_errors = 0` and X/Z bounds within the Minecraft world border, the Java CPU rule can use bit lifting to find offset-compatible columns first. It then checks faces and gradients over the Y range. The Bedrock rule and searches with a nonzero error budget use tiled scanning.

The Bedrock hash multiplies X and Z by 3,129,871 and 116,129,781 respectively in 64-bit arithmetic, XORs the products, then evaluates `h * (42_317_861 * h + 11)` with wrapping. Bits 16–47 are interpreted as a signed 32-bit seed. The generator XORs that seed with `0x6a09e667f3bcc909`, applies Stafford mix13 to the resulting word and to that word plus `0x9e3779b97f4a7c15`, then takes the high four bits of three successive xoroshiro128++ outputs. X, Y, and Z use those outputs in order, including when the block's Y displacement is fixed. This mixing and output selection prevent reuse of Java's low-bit lifting search.

## Gradients

Choose the boundary visible in the screenshot once in `game.gradient_rule`. Each `[[gradients]]` row names the observed block and its relative position. The rule evaluates the observed block at the resulting absolute world Y, so gradient observations constrain the candidate origin Y. When `max_errors = 0`, the search Y range is narrowed automatically to heights compatible with the gradient observations.

| Rule | Materials | Randomized heights | Backend |
| --- | --- | --- | --- |
| `java/bedrock-floor-v3` | `minecraft:bedrock` and `minecraft:deepslate` | Y = −63 through −60 | CPU, wgpu |
| `java/deepslate-transition-v3` | `minecraft:deepslate` and `minecraft:stone` | Y = 1 through 7 | CPU, wgpu |
| `java/nether-floor-v1` | `minecraft:bedrock` and `minecraft:netherrack` | Y = 1 through 4 | CPU, wgpu |
| `java/nether-ceiling-v1` | `minecraft:bedrock` and `minecraft:netherrack` | Y = 123 through 126 | CPU, wgpu |
| `bedrock/overworld-floor-v1` | Bedrock presence or absence | Y = −62 through −60 | CPU |
| `bedrock/deepslate-transition-v1` | `minecraft:deepslate` and `minecraft:stone` | Y = 1 through 7 | CPU, wgpu |
| `bedrock/nether-floor-v1` | Bedrock presence or absence | Y = 2 through 4 | CPU |
| `bedrock/nether-ceiling-v1` | Bedrock presence or absence | Y = 123 through 126 | CPU |

For Java's Overworld bedrock floor, a deepslate observation means deepslate is visible where the bedrock rule leaves a gap. At either deepslate transition, it means the transition generated deepslate in place of stone. Overworld Java rules use the xoroshiro positional random source. The Nether floor has solid bedrock at Y = 0 and netherrack above Y = 4; the Nether ceiling has solid bedrock at Y = 127 and netherrack below Y = 123. Nether Java rules use `game.world_seed` with the legacy Java 48-bit LCG positional random source, with the string hashes `minecraft:bedrock_floor` and `minecraft:bedrock_roof`. All Java rules assume solid base terrain. Caves, ores, structures, retrogen, and other surface overrides lie outside this model. [Minecraft Overworld surface rules](https://mcasset.cloud/1.21.11/data/minecraft/worldgen/noise_settings/overworld.json)

Bedrock's `bedrock/deepslate-transition-v1` uses `game.world_seed` and the same xoroshiro positional random source as the Overworld Java rules, seeded with the string `minecraft:depth_based_layer` instead of `minecraft:deepslate`. It models the multinoise Overworld's solid base terrain: deepslate is generated at Y ≤ 0 and stone at Y ≥ 8, with randomized transition heights at Y = 1 through 7. Caves, aquifers, ores, structures, retrogen, chunk blending, and stone variants such as andesite, diorite, and granite lie outside this model.

Bedrock Edition bedrock-thickness rules accept `minecraft:bedrock` as a filled observation. Any other namespaced block ID means bedrock is absent at that position. Observations must fall within the selected five-layer band, including its solid layers. The Overworld band starts at Y = −64, the Nether floor starts at Y = 0, and the Nether ceiling starts at Y = 127 and extends downward. Ordinary Overworld generation has no bedrock ceiling.

Bedrock Edition initializes MT19937 independently for each chunk. The seed is the sum of the signed chunk X and Z multiplied by their respective constants, reduced modulo 2³². The column index is `i = 16 * (x & 15) + (z & 15)`, using arithmetic right shift by four to obtain each chunk coordinate from its block coordinate. Let `draw[i]` be the zero-indexed tempered 32-bit output.

| Boundary | Chunk X multiplier | Chunk Z multiplier | Contiguous thickness |
| --- | --- | --- | --- |
| Overworld floor | 341872712 | 132899541 | `2 + (draw[i] & 3)` |
| Nether floor | 341873128712 | 132897987541 | `2 + (draw[i] & 3)` |
| Nether ceiling | 341873128712 | 132897987541 | `1 + draw[256 + i] % 5` |

The Nether ceiling uses the same stream after all 256 floor draws. These Bedrock Edition thickness rules need no world seed. Chunk-aligned translations that preserve the 32-bit chunk seed reproduce the whole pattern, even across chunk boundaries. For example, a shift of `(1_039_952, 21_376)` blocks preserves the Overworld floor, and `(444_704, -771_328)` preserves both Nether boundaries. This makes bedrock useful within a bounded region or alongside other observations. The model uses integer block coordinates from placement. A game read path that rounds positions to floats can sample adjacent columns beyond ±2²⁴. [Independent Overworld analysis](https://github.com/TrentFeldman/RokkDoxx#how-it-works)

The Windows 26.71 executable (package 1.26.7101.0) was decompiled at image base `0x140000000`. The vanilla offset sampler is at `0x144cc55b0`. The Overworld and Nether chunk entry points are at `0x147f60ec0` and `0x147f3af90`, respectively, and call the floor writer at `0x144f58a30`. The Nether then calls the roof writer at `0x144f58bb0`. The bounded MT19937 draw at `0x140bc4240` takes the unsigned remainder of one tempered output. The terrain formulas matched 406,272 Overworld columns across five saves and 14,080 columns per Nether boundary in one save.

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

The [Bedrock Overworld fixture](../tests/all_rules/bedrock-floor-1.toml) is runnable as a schema v2 example. Rules can be combined within an edition. `--backend auto` selects a compatible backend.
