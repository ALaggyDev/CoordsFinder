# CoordsFinder

CoordsFinder finds Minecraft coordinates from block patterns observed in screenshots. Schema v2 combines face rotations, model offsets, and terrain gradients in one search.

CoordsFinder is written in Rust and includes a portable multithreaded CPU backend and a [wgpu](https://wgpu.rs/) compute backend, so one build works across CPU-only systems, Vulkan, DirectX 12, and Metal.

Exact Java offset searches use fanda857 and epic10l2's fast bit lifting algorithm, including partial axes and clipped pointed dripstone offsets. [Bit lifting reference](./docs/fast_bit_lifting.rs)

Check out my video on YouTube!

Links:

-   [YouTube Video](https://www.youtube.com/watch?v=gXTN9DD_Cp0)
-   [WebCoordsFinder](https://github.com/ALaggyDev/WebCoordsFinder)
-   [Colab Notebook](https://colab.research.google.com/drive/17qih1n6VpQx_77C2spIF-JOJp17y9Jt6?usp=sharing)

If you like this project, please star it on GitHub and share it with your friends!

If you want to include CoordsFinder in your own video/project, please credit me and my project as a gesture of kindness. Thank you!

## Usage

### Google Colab

You can run CoordsFinder directly on Google Colab with [this notebook](https://colab.research.google.com/drive/17qih1n6VpQx_77C2spIF-JOJp17y9Jt6?usp=sharing), without needing to install anything! An NVIDIA Tesla T4 GPU is available for free.

### Pre-built binaries

Pre-built binaries are available for Windows, Linux, and Apple-silicon Macs. Each binary includes both the CPU and GPU backends. Download the latest version from the [releases page](https://github.com/ALaggyDev/CoordsFinder/releases/latest).

The CPU backend has no additional runtime requirements. The optional GPU backend needs a driver with wgpu's `SHADER_INT64` feature. This is available through Vulkan, DirectX 12 with DXC, and Metal 2.3+ on supported hardware. In the default `auto` mode, CoordsFinder uses a compatible GPU when available and otherwise falls back to CPU.

### Desktop app

Choose a `coordsfinder-gui` download for your platform from the [releases page](https://github.com/ALaggyDev/CoordsFinder/releases/latest). On macOS, unzip the download and open `CoordsFinder.app`. On Linux, make the downloaded binary executable and launch it from your desktop or terminal. The Linux desktop app uses OpenGL, with an XDG Desktop Portal or Zenity for the file dialogs.

Open, drop, or paste a TOML, JSON, or legacy `.conf` search config. You can use a config exported by WebCoordsFinder or try [`examples/v2.toml`](./examples/v2.toml). The main screen summarizes the bounds, headings, scan order, error budget, observation rules, and planned work. Leave **Backend** on **Auto** and click **Start scan**. The scan shows compact progress counts, elapsed time, throughput, and estimated time remaining. Open **Details** to view or copy the complete configuration, tile sizes, and device diagnostics.

Click **Copy** on a match to copy its coordinates, or **Export CSV** after the scan finishes or stops. The table previews up to 10,000 matches. The CSV includes all matches found, with an empty Y field when the search can't resolve height.

To run the desktop app from source with Rust 1.95 or later:

```sh
cargo run --release -p coordsfinder-gui
```

### Build with Cargo

Requirements:

-   Rust 1.87 or newer
-   A supported GPU and driver if you want to use the optional GPU backend

Build and test:

```sh
cargo build --release
cargo test
```

The executable is `target/release/coordsfinder` (`coordsfinder.exe` on Windows).

## Run

Pass a schema v2 TOML or JSON file or a legacy `.conf` file directly to CoordsFinder. Run `coordsfinder` on its own in a terminal, or use `coordsfinder interactive`, to open the keyboard-driven launcher.

In the launcher, press Enter at the output path prompt to start the scan. Supply a path to append matches to a file, or leave it blank to show matches only in the terminal. After the scan ends, press any key to close the launcher.

```sh
coordsfinder ./examples/v2.toml
coordsfinder inspect ./examples/v2.toml
coordsfinder rules
```

Use `coordsfinder scan CONFIG` to name the scan subcommand explicitly. Pass `-` as the config path to read stdin. In a terminal, paste the config, then type `EOF` on its own line and press Enter. Enter `-` at the launcher's config prompt to paste there too. Piped input reads to the end of the stream.

```sh
coordsfinder inspect - < ./examples/v2.toml
# PowerShell
# Get-Content -Raw ./examples/v2.toml | coordsfinder inspect -
```

Matches stream to stdout in a coordinate table. Use `--format jsonl` for one JSON object per match with `x`, `y`, `z`, `heading` in degrees, and `mismatches`. Unknown heights appear as `?` in the table and `null` in JSONL. Use `--output FILE` to append a plain copy in the chosen format.

```sh
coordsfinder ./example.conf --backend cpu --threads 8
coordsfinder ./examples/v2.toml --format jsonl --output matches.jsonl
```

Plans, device details, progress, and the final count go to stderr. The live display shows percent complete, elapsed time, estimated time remaining, throughput, and match count. Use `--progress log` for periodic lines or `--progress off` to hide progress. Color follows terminal support by default and can be controlled with `--color always` or `--color never`. Press Ctrl+C to stop a scan with exit code 130. Use `coordsfinder --help` for commands and `coordsfinder scan --help` for scan options.

## Schema v2

V2 configs use named blocks, screenshot-local faces, and half-open search bounds. Texture and offset searches and Java gradients support CPU and wgpu. Bedrock Edition gradients use the CPU. See the [schema v2 guide](./docs/schema-v2.md) for rule IDs and examples and the [codebase guide](./docs/codebase-guide.md) for development.

## Legacy `.conf` format

An example search config is included in [`example.conf`](./example.conf). It is a simple INI-like file with the following sections:

```ini
# Comments start with a hash. (#)

algorithm = Vanilla-3             # Vanilla-1, Vanilla-2, Vanilla-3, Sodium-1, Sodium-2
scanOrder = spiral                # linear, spiral, reverse-spiral
directions = [0]                  # 0, 90, 180, 270

xRange = (-5000, 5000)
yRange = (-60, 0)
zRange = (-5000, 5000)

errorTolerance = 0                # Maximum number of block errors accepted

cpuTileSize = (1024, 1024)
gpuTileSize = (8192, 8192)
verbose = false

[filter]
# x y z | variant [side|netherrack-<face>]
-6 0 0 | 3
-5 0 0 | 3
-6 0 -1 | 0 side
-5 0 -1 | 1 side
0 1 0 | 2 netherrack-up
0 1 0 | 0 netherrack-north
```

More examples can be found in the [`examples`](./examples) folder.

### Algorithm

Use the tables below for Java Edition. Bedrock Edition inputs use schema v2. Its texture, offset, and bedrock generation rules are listed in the [schema v2 guide](./docs/schema-v2.md).

| Minecraft version | Algorithm   |
| ----------------- | ----------- |
| <= 1.12.2         | `Vanilla-1` |
| 1.13-1.21.1       | `Vanilla-2` |
| 1.21.2+           | `Vanilla-3` |

| Sodium version | Minecraft version | Algorithm                     |
| -------------- | ----------------- | ----------------------------- |
| 1.0-4.1        | 1.16-1.18.2       | `Sodium-1`                    |
| 4.2-4.8        | 1.19-1.19.3       | `Sodium-2`                    |
| 4.9+           | 1.19.3+           | Use the matching Vanilla mode |

### Scan order

Scan order determines the order in which tiles are scanned.

-   `linear` starts from the minimum X/Z corner and moves to the maximum X/Z corner.
-   `spiral` begins at the center and scans in a clockwise spiral pattern.
-   `reverse-spiral` scans the same spiral path in reverse, from the outside inward.

### Directions

`directions` are **very important** if the cardinal direction of the screenshot is unknown. They tell CoordsFinder whether it should rotate the filter offsets and variants.

```ini
directions = [0, 90, 180, 270]
```

For example, if `directions = [0, 180]`, CoordsFinder scans the filter as-is and also scans it rotated 180 degrees horizontally. Four-state top-face samples are rotated with the direction; two-state `side` samples are not.

If the screenshot direction is unknown, it is recommended to use `directions = [0, 90, 180, 270]` or `directions = [0, 180]`.

NOTE: The `directions` are applied differently depending on top/bottom, side or netherrrack faces. Normal users should not need to worry about this.

### Scan ranges

The scan ranges define the candidate coordinate area. Range ends are exclusive.

### Error tolerance

Error tolerance dictates the maximum number of non-matching block errors allowed per candidate. Multiple face filters at the same offset are combined and count as one block error.

Note that error tolerance **severely impacts** performance. It is not recommended to use an error tolerance above 3.

### Tile sizes & verbosity (advanced)

The default tile sizes and verbosity are reasonable and typically do not need to be changed.

```ini
cpuTileSize = (1024, 1024)
gpuTileSize = (8192, 8192)
verbose = false
```

The selected backend uses its matching tile size, which determines the X/Z area scanned per work item. The legacy `cudaTileSize` name is accepted as an alias for `gpuTileSize`, so existing configs continue to work. Verbose mode prints a progress line for every work item unless `--progress off` is set.

### Filters

Filter rows use one of these forms:

```text
x y z | variant
x y z | variant side
x y z | variant netherrack-<face>
```

The first three numbers are the relative block coordinates to an origin. The fourth number is the visible texture rotation.

Depending on the type of block faces, additional keywords need to be used:

-   For ordinary rotated blocks (e.g., grass block, dirt, stone, etc.), no additional keywords are needed.
-   For side faces on mirrored blocks (e.g., stone, deepslate), the `side` keyword are used to indicate that the filter is a side face.
-   For netherrack, the `netherrack-<face>` keyword is used to indicate the direction of the face. The `<face>` can be one of `up`, `down`, `north`, `south`, `east`, or `west`.

Multiple filters on the same block offset are merged into one block constraint to improve performance.

### Block offsets

Add an `[offsets]` section to search from the visible displacement of flowers,
grass, pointed dripstone, and other blocks with random model offsets:

```ini
[offsets]
# Relative block position | X Y Z seed nibbles [dripstone]
2 0 -1 | 11 * 5
1 0 0 | 3 2 15
3 0 -2 | 3 * 12 dripstone
```

Each displacement is expressed as a seed nibble from `0` to `15`, matching the
offset sliders in WebCoordsFinder. Use `*` for an unknown axis, including Y for
blocks that only shift horizontally. Block positions are signed 32-bit offsets
from the candidate origin. `[filter]` may be omitted. For offset-only searches,
`yRange` and `errorTolerance` are optional and default to `(0, 1)` and `0`.
`algorithm` is also optional because it only affects texture filters; `xRange`
and `zRange` are still required. Searches with texture filters still require
`algorithm`, `yRange`, and `errorTolerance`.

The horizontal displacement is `((n / 15.0f) - 0.5) * 0.5` blocks. With the
`dripstone` marker, it is clipped to ±0.125 blocks: nibbles `0`–`3` are equivalent,
as are `12`–`15`. All equivalent seeds are accepted throughout lifting.

Directions rotate both block positions and observed displacements.
Offset observations must match exactly; `errorTolerance` applies to texture
filters only. When both sections are present, textures are checked only at
X/Z positions that satisfy the offsets.

Offset searches use the [fast bit lifting algorithm](./docs/fast_bit_lifting.rs).
It can find all matching coordinates in a 60 million block world in about 10 seconds.
The algorithm is very fast because it lifts the bits of XZ coordinates bit by bit
using a Hensel-style bit lifting.

Offsets alone cannot determine the origin's Y coordinate. By default, each X/Z
is reported once with `?` for the unknown Y coordinate. Offset-only searches
ignore `yRange`, including when it is explicitly set.
Add texture filters to resolve height.
`algorithm` selects the texture algorithm and does not affect
offsets. A runnable full XYZ example is included in
[`examples/Block offsets.conf`](./examples/Block%20offsets.conf).

## Speed

Benchmark setup:

-   Benchmark config: [`benchmark.conf`](./examples/benchmark.conf)
-   Search area: -225000 to 225000 in X/Z, -60 to 0 in Y (Donut SMP area)
-   Error tolerance: 0
-   CPU: AMD Ryzen AI 9 365 (10 cores, 20 threads)
-   GPU: NVIDIA RTX 5080 Laptop
-   OS: Windows 11, on MSVC

EDIT: Several performance improvements were made, benchmark results are now updated!

|                   | CPU (1 thread)   | CPU (20 threads) | GPU (Vulkan)        |
| ----------------- | ---------------- | ---------------- | ------------------- |
| Peak position/sec | 188M             | 2,180M           | **155,000M!**       |
| Estimated time    | 17 hours 57 mins | 1 hours 33 mins  | **1 mins 18 secs!** |

## FAQs

### Which blocks have texture rotations?

Here's a list of blocks that have "texture rotations", as of Minecraft 1.21.11. Note that I may have missed some blocks, and not all of them have been tested.

-   Grass block
-   Rooted Dirt
-   Dirt
-   Dirt path
-   Stone & Infested stone, with side face variants
-   Deepslate & Infested deepslate, with side face variants
-   Bedrock, with side face variants
-   Sculk, with side face variants
-   Podzol
-   Mycelium
-   Sand
-   Red sand
-   All 16 colors of concrete powder
-   Lily pad
-   Sea pickle?
-   Turtle egg?
-   Netherrack

### Which blocks have random block offsets?

All grass, flowers, bamboo, dripstone and other similar blocks have random block offsets.

Unlike texture rotations, block offsets can be scanned efficiently with the fast bit lifting algorithm - we can find all matching coordinates in a 60 million block world in about 10 seconds!

### How does texture rotation cracking even work?

I will spare my words here and instead link to these amazing resources that explain the concept in detail:

-   [Texture Rotation Reverser Java](https://github.com/19MisterX98/TextureRotations) by 19MisterX98
-   [Texture Exploit Guide](https://gitea.com/ChromeCrusher/Texploit-Guide) by ChromeCrusher

### What is the difference between WebCoordsFinder and CoordsFinder?

WebCoordsFinder is a web-based app. It allows users to upload a screenshot, draw the grid, mark the texture rotations or block offsets, and either perform the scan on the app or download a config file to use in CoordsFinder. It is a convenient way to generate a config file without having to painstakingly mark and write it by hand.

CoordsFinder is a command-line tool that performs the actual brute-force search. It supports multithreaded CPU scanning and GPU acceleration through wgpu, and is much faster than the built-in WebCoordsFinder scanner on supported hardware.

In short: Start with WebCoordsFinder, and either use the built-in scanner or use CoordsFinder.

### I don't have a compatible GPU but I want to scan faster! What should I do?

Use the free [Google Colab notebook](https://colab.research.google.com/drive/17qih1n6VpQx_77C2spIF-JOJp17y9Jt6?usp=sharing)!

### Why did Windows say that the display driver stopped responding, or why did wgpu panic in `Buffer::map_async`?

Windows can reset the graphics driver when one GPU work item runs for too long; this is called Timeout Detection and Recovery (TDR). After a reset, wgpu may instead panic with a validation error in `Buffer::map_async`, such as `Buffer with '' label is invalid`. This is a symptom of the GPU timeout. Reduce `gpuTileSize`, especially when using a nonzero `errorTolerance`, so each work item finishes sooner. If the scan is stable and work items finish quickly, increase `gpuTileSize` to reduce per-tile overhead.

### How is CoordsFinder so fast?

It is fast because:

-   It is written in Rust, which is a compiled language with predictable performance.
-   It uses multithreading on the CPU and compute shaders on the GPU to massively parallelize the search.
-   The search implementations avoid unnecessary work in their inner loops and share precomputed scan data across candidates.

Optimization improvements and suggestions are very much appreciated!

### Why is texture rotation cracking relatively unknown to the Minecraft community?

Honestly I have no idea. Texture rotation cracking is certainly not a new concept, and there's a lot of information about it online (the earliest reference I can find was from 2019 by [hacker mann](https://www.youtube.com/watch?v=6__hO4cc1pA)!). However, most of the information just didn't reach the general Minecraft community somehow. Instead, bedrock cracking and "cloud cracking" have taken the spotlight instead of texture rotation cracking, which is a shame.

Now, WebCoordsFinder basically perfected texture rotation cracking and made it accessible to everyone. I hope that this project will help spread awareness of texture rotation cracking and its immense power!

## Contributing

AI contributions are generally welcomed, as long as the following requirements are satisfied:
- A human must be in the loop to review and make changes before submitting. The reason being that current-day AI can still make mistakes that are not easily caught by themselves.
- Try keeping the code clean and maintainable, to a reasonable degree achievable by current-day AI tools. Avoid unnecessary complexity or hard-to-follow optimizations if possible.
- For big changes, you may want to discuss with the creator first to avoid wasted effort.
