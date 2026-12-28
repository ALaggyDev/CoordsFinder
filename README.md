# CoordsFinder

CoordsFinder finds Minecraft coordinates from block patterns in screenshots. Point it at what you can see in a screenshot (texture rotations on block faces, random block offsets from grass or dripstone, and terrain boundaries like bedrock floors or the deepslate transition), give it the area to search, and it hands back the coordinates and headings that match.

The current version is schema v2. One search can mix all three observation types, works for both Java and Bedrock Edition, and runs on CPU or GPU. The project is written in Rust, with a multithreaded CPU backend and a [wgpu](https://wgpu.rs/) compute backend, so the same build works on CPU-only machines, Vulkan, DirectX 12, and Metal.

![CoordsFinder desktop app showing a scan in progress](docs/GUI.png)

Exact Java offset searches use fanda857 and epic10l2's fast bit lifting algorithm, including partial axes and clipped pointed dripstone offsets. [Bit lifting reference](./docs/fast_bit_lifting.rs)

Check out my video on YouTube! If you like this project, please star it on GitHub and share it with your friends. If you want to include CoordsFinder in your own video or project, please credit me and the project. Thank you!

- [YouTube Video](https://www.youtube.com/watch?v=gXTN9DD_Cp0)
- [WebCoordsFinder](https://github.com/ALaggyDev/WebCoordsFinder)
- [Colab Notebook](https://colab.research.google.com/drive/17qih1n6VpQx_77C2spIF-JOJp17y9Jt6?usp=sharing)

## Downloading

Pre-built binaries for Windows, Linux, and Apple-silicon Macs are on the [releases page](https://github.com/ALaggyDev/CoordsFinder/releases/latest). Each platform has both the `coordsfinder` command-line tool and the `coordsfinder-gui` desktop app.

The CPU backend has no extra runtime requirements. The optional GPU backend needs a driver with wgpu's `SHADER_INT64` feature, which is available through Vulkan, DirectX 12 with DXC, and Metal 2.3+ on supported hardware. In the default `auto` mode, CoordsFinder tries the GPU first and quietly falls back to the CPU if no compatible adapter is available.

If you don't have a compatible GPU and want to scan faster, you can also run CoordsFinder on [Google Colab](https://colab.research.google.com/drive/17qih1n6VpQx_77C2spIF-JOJp17y9Jt6?usp=sharing) for free with an NVIDIA Tesla T4.

## Desktop app

The desktop app is the easiest way to try a config. Grab `coordsfinder-gui` for your platform. On macOS, unzip the download and open `CoordsFinder.app`. On Linux, make the binary executable and launch it from your desktop or a terminal; the Linux build uses OpenGL and an XDG Desktop Portal or Zenity for file dialogs.

Open, drag and drop, or paste a schema v2 TOML/JSON config or a legacy `.conf` file (including configs exported by WebCoordsFinder). The main window summarizes the game, bounds, headings, scan order, error budget, observation counts, and planned work. Leave **Backend** on **Auto** and press **Start scan**. While it runs you get a progress bar with elapsed time, candidate rate, and a time estimate, plus a **Cancel** button.

Click **Details…** to see the full configuration, tile sizes, device diagnostics, and scan status, with a button to copy the whole report. Matches show up in a table as they're found, with a **Copy** button on each row that copies its `X Y Z`. The table previews up to 10,000 matches, and once a scan finishes or is stopped, **Export CSV…** saves every match found, with an empty Y column when the search can't determine height.

To run the desktop app from source you'll need Rust 1.95 or newer:

```sh
cargo run --release -p coordsfinder-gui
```

## Command line

The CLI got a rewrite too. You can pass a config straight to it, use one of the subcommands, or run it with no arguments in a terminal to open the keyboard-driven launcher.

```sh
coordsfinder ./examples/v2.toml            # scan with a config
coordsfinder scan ./examples/v2.toml       # same thing, explicitly
coordsfinder inspect ./examples/v2.toml    # validate and preview CPU/GPU plans
coordsfinder rules                         # list supported schema v2 rule IDs
coordsfinder interactive                   # open the launcher
```

Running `coordsfinder` with no arguments opens the launcher as well. From there you can start a search, inspect a config, browse the rules, or exit. When starting a search, pick the config path, choose a backend, and optionally give a file to append matches to; leaving the output path blank prints matches to the terminal only. After an action finishes or fails, press any key to close the launcher. Choosing Exit, pressing Esc, or pressing Ctrl+C closes it immediately.

To read a config from stdin, pass `-` as the path. In a terminal you can paste the config and then type `EOF` on its own line and press Enter; piped input reads until the end of the stream.

```sh
coordsfinder inspect - < ./examples/v2.toml
# PowerShell
# Get-Content -Raw ./examples/v2.toml | coordsfinder inspect -
```

Matches stream to stdout as an aligned table. Use `--format jsonl` for one JSON object per match with `x`, `y`, `z`, `heading`, and `mismatches`. Unknown heights show up as `?` in the table and `null` in JSONL. Add `--output FILE` to append a plain copy in the chosen format.

```sh
coordsfinder ./examples/v2.toml --backend cpu --threads 8
coordsfinder ./examples/v2.toml --format jsonl --output matches.jsonl
```

Plans, device details, progress, and the final count go to stderr, so stdout stays clean when you're piping results. The live display shows percent complete, elapsed time, ETA, throughput, and match count. `--progress log` prints periodic lines and `--progress off` turns progress off. Color is detected per stream and can be forced with `--color always` or disabled with `--color never`. Ctrl+C stops a scan cleanly with exit code 130. Run `coordsfinder --help` and `coordsfinder scan --help` for the full option list.

## Schema v2 configs

Schema v2 configs can be TOML or JSON, and both use the same field names. A config has a small `[game]` section, a `[search]` section, and one or more observation lists (`[[faces]]`, `[[offsets]]`, `[[gradients]]`). Here's the runnable [`examples/v2.toml`](./examples/v2.toml):

```toml
schema = 2

[game]
edition = "java"
game_version = "1.21.11"
texture_rule = "java/vanilla-v3"
offset_rule = "java/block-offset-v1"
gradient_rule = "java/deepslate-transition-v3"
world_seed = 12345

[search]
x_range = [-8, 9]
y_range = [-4, 5]
z_range = [-8, 9]
headings = [0, 90, 180, 270]
max_errors = 0

[[faces]]
pos = [0, 0, 0]
block = "minecraft:netherrack"
face = "up"
turn = 0
mirror = false

[[offsets]]
pos = [0, 0, 1]
block = "minecraft:pointed_dripstone"
codes = { x = 2, z = 10 }

[[gradients]]
pos = [1, 0, 0]
block = "minecraft:deepslate"
```

A few things worth knowing:

- `search.x_range`, `y_range`, and `z_range` are half-open, so `[-8, 9]` covers `-8` through `8`. `y_range` can also be a single number, which means a one-block range. Offset-only searches can leave it out and get `?` for height.
- `headings` are the screenshot directions to try (`0`, `90`, `180`, `270`) and default to `[0]`. `max_errors` defaults to `0`, `order` defaults to `linear` (the other choices are `spiral` and `reverse-spiral`), and the tile sizes default to `[128, 128]` on CPU and `[8192, 8192]` on GPU.
- Each observation has a `pos` relative to one reference block and a namespaced `block` name. Observations at the same position use the same block name, and that position costs at most one error even if several checks on it fail.
- Faces use `face = "up" | "down" | "north" | "south" | "east" | "west"`, a clockwise `turn` in degrees from the reference texture, and an optional `mirror` flag.
- Offsets use `codes = { x = ..., z = ... }` (and `y` if needed) with seed nibbles from `0` to `15`. Leave out axes you can't observe, but give at least one.
- Gradients just give `pos` and `block`. The boundary itself is chosen once in `game.gradient_rule`.
- `game.world_seed` is needed by Java gradient rules and the Bedrock deepslate transition.
- You only need the rule fields for the observation types you actually use: `texture_rule` for faces, `offset_rule` for offsets, and `gradient_rule` for gradients.

Running `coordsfinder inspect CONFIG` is a quick way to validate a config and see the resolved rules, bounds, and CPU/GPU plans without opening a GPU device. The [schema v2 guide](./docs/schema-v2.md) has the full field reference and details.

## Rules in schema v2

Every observation family has one or more rule IDs. `coordsfinder rules` prints the current list, and each rule declares whether it supports CPU, wgpu, or both.

### Faces and texture rules

Use `java/vanilla-v1`, `java/vanilla-v2`, `java/vanilla-v3`, `java/sodium-v1`, `java/sodium-v2`, or `bedrock/vanilla-v1`. All of them run on both CPU and wgpu. Java and Sodium pick built-in vanilla block models by block ID (dirt, netherrack, stone, upright deepslate, and so on). For Bedrock, use faces that are configured as isotropic in the resource pack; `bedrock/vanilla-v1` uses the four-way coordinate rotation those faces share.

`mirror = true` flips the reference texture horizontally before applying the turn. If you can see the angle but aren't sure about the flip, leave `mirror` out.

#### Algorithm

Which texture rule goes with which Minecraft version:

| Minecraft version | Rule                               |
| ----------------- | ---------------------------------- |
| <= 1.12.2         | `java/vanilla-v1`                  |
| 1.13 - 1.21.1     | `java/vanilla-v2`                  |
| 1.21.2+           | `java/vanilla-v3`                  |
| Bedrock           | `bedrock/vanilla-v1`               |

For Sodium users, pick the matching version family:

| Sodium version | Minecraft version | Rule                          |
| -------------- | ----------------- | ----------------------------- |
| 1.0 - 4.1      | 1.16 - 1.18.2     | `java/sodium-v1`              |
| 4.2 - 4.8      | 1.19 - 1.19.3     | `java/sodium-v2`              |
| 4.9+           | 1.19.3+           | Matching `java/vanilla-vN`    |

### Block offsets

`java/block-offset-v1` uses Java seed nibbles `0` through `15`. Pointed dripstone and sulfur spikes use the clipped horizontal range where `0`-`3` and `12`-`15` are equivalent within each group. If an axis isn't visible, leave it out (for example, skip Y for blocks that only shift horizontally).

`bedrock/block-offset-v1` covers vanilla Bedrock offsets. Codes run from `0` to `15` in order of increasing displacement, and code `c` picks `min + (max - min) * c / 15` on that axis. Short grass, fern, and short/tall dry grass use `[-0.25, 0.25]` on X/Z and `[-0.2, 0]` on Y. Pointed dripstone and sulfur spikes have 16 steps in `[-0.125, 0.125]`; measure bamboo from its block-specific reference point.

Exact Java searches on CPU (zero errors, X/Z inside the world border) use bit lifting to find matching X/Z columns first, then check faces and gradients over the Y range. Bedrock offsets and searches with a nonzero error budget use the normal tiled scan. Offsets alone can't determine height: the result has `?`/`null` for Y unless you add faces or gradients to resolve it. Headings rotate both block positions and observed displacements.

### Gradients

Gradient rules constrain the origin's Y coordinate from a terrain boundary in the screenshot. Pick one rule in `game.gradient_rule`, then each `[[gradients]]` row names the observed block and its relative position. With `max_errors = 0`, the search automatically narrows `y_range` to heights that fit the observations.

| Rule | Sees | Randomized Y | Backend |
| --- | --- | --- | --- |
| `java/bedrock-floor-v3` | `minecraft:bedrock` and `minecraft:deepslate` | -63 through -60 | CPU, wgpu |
| `java/deepslate-transition-v3` | `minecraft:deepslate` and `minecraft:stone` | 1 through 7 | CPU, wgpu |
| `java/nether-floor-v3` | `minecraft:bedrock` and `minecraft:netherrack` | 1 through 4 | CPU, wgpu |
| `java/nether-ceiling-v3` | `minecraft:bedrock` and `minecraft:netherrack` | 123 through 126 | CPU, wgpu |
| `bedrock/overworld-floor-v1` | Bedrock presence or absence | -62 through -60 | CPU |
| `bedrock/deepslate-transition-v1` | `minecraft:deepslate` and `minecraft:stone` | 1 through 7 | CPU, wgpu |
| `bedrock/nether-floor-v1` | Bedrock presence or absence | 2 through 4 | CPU |
| `bedrock/nether-ceiling-v1` | Bedrock presence or absence | 123 through 126 | CPU |

Java Overworld rules use the xoroshiro positional random source. Java Nether rules use `game.world_seed` with the legacy 48-bit LCG positional random source. Bedrock's deepslate transition also needs `game.world_seed` and uses xoroshiro with the `minecraft:depth_based_layer` salt. Bedrock's bedrock-thickness rules need no seed at all; they generate MT19937 chunk thicknesses that are independent of the world seed. See the [schema v2 guide](./docs/schema-v2.md#gradients) for the exact formulas and the Bedrock Overworld fixture.

All Java rules assume solid base terrain. Caves, ores, structures, retrogen, and other surface overrides fall outside the model, and the Bedrock rules similarly ignore caves, aquifers, ores, structures, retrogen, chunk blending, and stone variants like andesite, diorite, and granite.

## Legacy `.conf` files

Old Java-only `.conf` files still load, including configs exported by WebCoordsFinder. You can pass them to the CLI or open them in the desktop app just like schema v2 configs, and the old algorithm names (`Vanilla-1` through `Vanilla-3`, `Sodium-1`, `Sodium-2`) map to the matching schema v2 texture rules.

Legacy offsets are exact-only, and the old format doesn't cover Bedrock, gradients, named blocks, or the per-observation schema v2 features. See [`example.conf`](./example.conf) and the [`examples`](./examples) folder for the format, or start with [`examples/v2.toml`](./examples/v2.toml) for new searches. When the docs or CLI mention a legacy algorithm, the [algorithm table](#algorithm) above tells you which version it's for.

## Building from source

The core CLI needs Rust 1.87 or newer; the desktop app needs Rust 1.95 or newer. A supported GPU and driver are only needed if you want to use the GPU backend.

```sh
cargo build --release            # CLI only
cargo build --release --workspace  # CLI and GUI
cargo test --workspace
```

The binaries end up in `target/release`: `coordsfinder` (`coordsfinder.exe` on Windows) and `coordsfinder-gui` (`coordsfinder-gui.exe` on Windows). On Linux, building the GUI needs the usual Wayland/X11 development headers plus OpenSSL.

## Speed

Benchmark setup:

- Config: [`examples/benchmark.conf`](./examples/benchmark.conf)
- Area: -225000 to 225000 in X/Z, -60 to 0 in Y (Donut SMP area)
- Error tolerance: 0
- CPU: AMD Ryzen AI 9 365 (10 cores, 20 threads)
- GPU: NVIDIA RTX 5080 Laptop
- OS: Windows 11, MSVC

|                   | CPU (1 thread)   | CPU (20 threads) | GPU (Vulkan)        |
| ----------------- | ---------------- | ---------------- | ------------------- |
| Peak position/sec | 188M             | 2,180M           | **155,000M!**       |
| Estimated time    | 17 hours 57 mins | 1 hours 33 mins  | **1 mins 18 secs!** |

## FAQ

### Which blocks have texture rotations?

Here's a list of blocks with texture rotations as of Minecraft 1.21.11. I may have missed some, and not all of them have been tested.

- Grass block
- Rooted dirt
- Dirt
- Dirt path
- Stone and infested stone, with side face variants
- Deepslate and infested deepslate, with side face variants
- Bedrock, with side face variants
- Sculk, with side face variants
- Podzol
- Mycelium
- Sand
- Red sand
- All 16 colors of concrete powder
- Lily pad
- Sea pickle?
- Turtle egg?
- Netherrack

### Which blocks have random block offsets?

Grass, flowers, bamboo, pointed dripstone, and other similar blocks all have random block offsets.

Unlike texture rotations, block offsets can be scanned very fast with bit lifting. Exact Java offset searches can cover a 60-million-block world area in around 10 seconds on CPU.

### How does texture rotation cracking even work?

I'll spare my own words and link to these resources, which explain it much better:

- [Texture Rotation Reverser Java](https://github.com/19MisterX98/TextureRotations) by 19MisterX98
- [Texture Exploit Guide](https://gitea.com/ChromeCrusher/Texploit-Guide) by ChromeCrusher

### What's the difference between WebCoordsFinder and CoordsFinder?

[WebCoordsFinder](https://github.com/ALaggyDev/WebCoordsFinder) is a web app. It lets you upload a screenshot, draw the grid, mark texture rotations or block offsets, and either scan in the browser or download a config for CoordsFinder. It's the easiest way to build a config without writing one by hand.

CoordsFinder is the native Rust tool that runs the search. You can use it from the desktop app or the command line, and it supports multithreaded CPU scanning plus GPU acceleration through wgpu, so it's much faster than the browser scanner on supported hardware. It also supports Bedrock, gradients, and combined searches through schema v2.

In short: start with WebCoordsFinder to make the config, then run it in CoordsFinder.

### I don't have a compatible GPU but want to scan faster. What should I do?

Use the free [Google Colab notebook](https://colab.research.google.com/drive/17qih1n6VpQx_77C2spIF-JOJp17y9Jt6?usp=sharing)! You get an NVIDIA Tesla T4 GPU without installing anything.

### Why did Windows say the display driver stopped responding, or why did wgpu panic in `Buffer::map_async`?

Windows resets the graphics driver when a single GPU work item runs too long. That's called Timeout Detection and Recovery (TDR). After a reset, wgpu may panic with a validation error in `Buffer::map_async`, such as `Buffer with '' label is invalid`. That's a symptom of the GPU timeout, not a separate bug.

Reduce the GPU tile size so each work item finishes sooner. In schema v2 that's `search.gpu_tile_size`; in a legacy config it's `gpuTileSize` (or the old `cudaTileSize` alias). If scans are stable and work items finish quickly, you can increase it to cut per-tile overhead.

### How is CoordsFinder so fast?

- It's written in Rust, a compiled language with predictable performance.
- It uses multithreading on the CPU and compute shaders on the GPU to parallelize the search.
- The inner loops avoid unnecessary work and share precomputed scan data across candidates.
- Exact Java offset searches use bit lifting instead of brute-forcing every column.

Optimization ideas and suggestions are very welcome!

### Why is texture rotation cracking still relatively unknown in the Minecraft community?

Honestly, I have no idea. Texture rotation cracking isn't new, and there's plenty of information about it online (the earliest reference I can find is from 2019 by [hacker mann](https://www.youtube.com/watch?v=6__hO4cc1pA)). Most of that information just never reached the general Minecraft community. Instead, bedrock cracking and "cloud cracking" took the spotlight, which is a shame.

WebCoordsFinder made texture rotation cracking much more accessible, and I hope this project helps spread it even further.

## Contributing

AI contributions are generally welcome as long as a human reviews and makes changes before submitting. Current AI tools can still make mistakes that are hard to catch on their own. Keep the code clean and maintainable, and avoid unnecessary complexity or hard-to-follow optimizations when you can. For big changes, it's worth talking to the creator first so you don't waste effort on something that doesn't fit.

See the [codebase guide](./docs/codebase-guide.md) if you want to dig into how the rule compilers, search planner, CPU/GPU backends, and GUI fit together.
