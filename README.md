# CoordsFinder

CoordsFinder is a blazingly fast general-purpose Minecraft coordinate scanner written in Rust. It can find the coordinates of a screenshot by scanning for patterns within the image. CoordsFinder v2 includes:
- A GUI app and a CLI tool
- CPU and GPU backends via [wgpu](https://wgpu.rs/)
- Java Edition and Bedrock Edition support
- Texture rotations
- Random block offsets
- Bedrock floors/ceilings and deepslate transitions

In Minecraft, texture rotations and random block offsets are derived from the block's position. So the textures and offsets you can see in a screenshot can reveal where the screenshot was taken. You mark a few of them, give CoordsFinder an area to search, and it checks every position until the pattern matches. Boundaries like the deepslate transition or bedrock floor can also tell you where you are.

**Update: CoordsFinder v2 now adds a new GUI app, a better CLI binary, a new config schema, support for Bedrock Edition and gradients!**

![CoordsFinder desktop app showing a scan in progress](docs/GUI.png)

Use the companion app [WebCoordsFinder](https://github.com/ALaggyDev/WebCoordsFinder) to generate a config from a screenshot: https://coordsfinder.com.

Check out my video on YouTube! If you like this project, please star it on GitHub and share it with your friends.

- [YouTube Video](https://www.youtube.com/watch?v=gXTN9DD_Cp0)
- [WebCoordsFinder](https://github.com/ALaggyDev/WebCoordsFinder)
- [Colab Notebook](https://colab.research.google.com/drive/17qih1n6VpQx_77C2spIF-JOJp17y9Jt6?usp=sharing)

## Downloading

Pre-built binaries for Windows, Linux, and Apple-silicon Macs are on the [releases page](https://github.com/ALaggyDev/CoordsFinder/releases/latest).

Each platform has both the `coordsfinder` command-line tool and the `coordsfinder-gui` desktop app.

If you don't have a compatible GPU and want to scan faster, you can also run CoordsFinder on [this Google Colab notebook](https://colab.research.google.com/drive/17qih1n6VpQx_77C2spIF-JOJp17y9Jt6?usp=sharing) for free with an NVIDIA Tesla T4.

## Desktop app

The desktop app is the easiest way to scan with CoordsFinder.

Download `coordsfinder-gui` for your platform. Give it a schema v2 TOML/JSON config or a legacy `.conf` file. The main window summarizes the game, bounds, headings, scan order, error budget, observation counts, and planned work. Leave **Backend** on **Auto** and press **Start scan**. While it runs you get a progress bar with elapsed time, candidate rate, and a time estimate, plus a **Cancel** button.

Click **Details…** to see the full configuration, tile sizes, device diagnostics, and scan status, with a button to copy the whole report. Matches show up in a table as they're found, with a **Copy** button on each row that copies its `X Y Z`. The table previews up to 10,000 matches, and once a scan finishes or is stopped, **Export CSV…** saves every match found, with an empty Y column when the search can't determine height.

![CoordsFinder desktop app showing a scan in progress](docs/GUI.png)

## Command line

The CLI got a rewrite too. You can pass a config straight to it, use one of the subcommands, or run it with no arguments in a terminal to open the keyboard-driven launcher.

```sh
coordsfinder                               # open the interactive launcher
coordsfinder ./examples/v2.toml            # scan with a config
coordsfinder scan ./examples/v2.toml       # same thing, explicitly
coordsfinder inspect ./examples/v2.toml    # validate and preview CPU/GPU plans
coordsfinder rules                         # list supported schema v2 rule IDs
```

Run `coordsfinder --help` and `coordsfinder scan --help` for the full option list.

## Schema v2 configs

Schema v2 configs can be TOML or JSON, and both use the same field names. A config has a small `[game]` section, a `[search]` section, and one or more observation lists (`[[faces]]`, `[[offsets]]`, `[[gradients]]`). Here's [an example](./examples/v2.toml):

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

- `game.world_seed` is needed by Java gradient rules and the Bedrock deepslate transition. Texture rotations don't need a seed.
- You only need the rule fields for the observation types you actually use: `texture_rule` for faces, `offset_rule` for offsets, and `gradient_rule` for gradients.

Running `coordsfinder inspect CONFIG` is a quick way to validate a config and see the resolved rules, bounds, and CPU/GPU plans without opening a GPU device. The [schema v2 guide](./docs/schema-v2.md) has the full field reference and details.

## Rules in schema v2

Every observation family has one or more rule IDs. `coordsfinder rules` prints the current list:

```
◆ Texture rules
  java/vanilla-v1
  java/vanilla-v2
  java/vanilla-v3
  java/sodium-v1
  java/sodium-v2
  bedrock/vanilla-v1

◆ Offset rules
  java/block-offset-v1
  bedrock/block-offset-v1

◆ Gradient rules
  java/bedrock-floor-v3
  java/deepslate-transition-v3
  java/nether-floor-v3
  java/nether-ceiling-v3
  bedrock/overworld-floor-v1
  bedrock/deepslate-transition-v1
  bedrock/nether-floor-v1
  bedrock/nether-ceiling-v1
```

### Texture rules

Pick the rule for your Minecraft version:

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

- `java/block-offset-v1` covers vanilla Java offsets. It uses Java seed nibbles `0` through `15`. Pointed dripstone and sulfur spikes use the clipped horizontal range where `0`-`3` and `12`-`15` are equivalent within each group. If an axis isn't visible, leave it out (for example, skip Y for blocks that only shift horizontally).

- `bedrock/block-offset-v1` covers vanilla Bedrock offsets. Codes run from `0` to `15` in order of increasing displacement, and code `c` picks `min + (max - min) * c / 15` on that axis. Short grass, fern, and short/tall dry grass use `[-0.25, 0.25]` on X/Z and `[-0.2, 0]` on Y. Pointed dripstone and sulfur spikes have 16 steps in `[-0.125, 0.125]`; measure bamboo from its block-specific reference point.

Exact Java searches on CPU (zero errors, X/Z inside the world border) use bit lifting to find matching X/Z columns first, then check faces and gradients over the Y range. Bedrock offsets and searches with a nonzero error budget use the normal tiled scan. Offsets alone can't determine height: the result has `?`/`null` for Y unless you add faces or gradients to resolve it. Headings rotate both block positions and observed displacements.

### Gradients

Gradients refer to terrain boundaries like bedrock floors, deepslate transitions, and nether ceilings.

Gradient rules tie the origin's Y coordinate to a terrain boundary. Pick one in `game.gradient_rule`, then list the blocks you can see in `[[gradients]]`.

| Rule | Blocks | Y range | Backend |
| --- | --- | --- | --- |
| `java/bedrock-floor-v3` | `bedrock`, `deepslate` | -63 to -60 | CPU, GPU |
| `java/deepslate-transition-v3` | `deepslate`, `stone` | 1 to 7 | CPU, GPU |
| `java/nether-floor-v3` | `bedrock`, `netherrack` | 1 to 4 | CPU, GPU |
| `java/nether-ceiling-v3` | `bedrock`, `netherrack` | 123 to 126 | CPU, GPU |
| `bedrock/overworld-floor-v1` | bedrock present/absent | -62 to -60 | CPU |
| `bedrock/deepslate-transition-v1` | `deepslate`, `stone` | 1 to 7 | CPU, GPU |
| `bedrock/nether-floor-v1` | bedrock present/absent | 2 to 4 | CPU |
| `bedrock/nether-ceiling-v1` | bedrock present/absent | 123 to 126 | CPU |

## Legacy `.conf` files

Old Java-only `.conf` files still work in both the CLI and desktop app. They only support exact offset searches and don't cover Bedrock Edition or gradients. See [`example.conf`](./example.conf) for the format. New searches should use v2 configs.

## Building from source

```sh
cargo build --release                # CLI only
cargo build --release --workspace    # CLI and GUI
cargo test --workspace
```

Binaries end up in `target/release`. On Linux, building the GUI needs Wayland/X11 dev headers and OpenSSL.

## Speed

Benchmark setup:

- Config: [`examples/benchmark.conf`](./examples/benchmark.conf)
- Area: -225000 to 225000 in X/Z, -60 to 0 in Y
- Error tolerance: 0
- CPU: AMD Ryzen AI 9 365 (10 cores, 20 threads)
- GPU: NVIDIA RTX 5080 Laptop

|                   | CPU (1 thread)   | CPU (20 threads) | GPU (Vulkan)        |
| ----------------- | ---------------- | ---------------- | ------------------- |
| Peak position/sec | 216M             | 2,510M           | **165,000M!**       |
| Estimated time    | 15 hours 38 mins | 1 hours 21 mins  | **1 mins 14 secs!** |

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

### How is CoordsFinder so fast?

- It's written in Rust, a compiled language with predictable performance.
- It uses multithreading on the CPU and compute shaders on the GPU to parallelize the search.
- The inner loops avoid unnecessary work and share precomputed scan data across candidates.
- Exact Java offset searches use bit lifting instead of brute-forcing every column.

## Contributing

AI contributions are generally welcomed, as long as the following requirements are satisfied:
- A human must be in the loop to review and make changes before submitting. The reason being that current-day AI can still make mistakes that are not easily caught by themselves.
- Try keeping the code clean and maintainable, to a reasonable degree achievable by current-day AI tools. Avoid unnecessary complexity or hard-to-follow optimizations if possible.
- For big changes, you may want to discuss with the creator first to avoid wasted effort.
