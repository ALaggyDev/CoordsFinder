# CoordsFinder codebase guide

CoordsFinder compiles screenshot observations into a search over coordinates and headings. It keeps input formats, Minecraft rules, search planning, compute execution, and the CLI in separate modules.

```text
src/
  config/
    legacy.rs                 Java-only .conf compatibility
    schema_v2.rs              Serde TOML and JSON input types
    mod.rs                    Shared ranges and search settings
  rules/
    texture/
      mod.rs                  Vanilla, Sodium, and Bedrock samplers
      models.rs               Weighted model orientation tables
      faces.rs                V2 face and model acceptance masks
      optifine.rs             Natural Textures face hash and transforms
      constraints.rs          Shared compact texture constraints
      legacy.rs               V1 numeric texture filters
    offsets.rs                Java displacement codes, masks, and seed
    gradient.rs               Seeded Java Overworld surface gradients
  search/
    compile.rs                Input validation and rule selection
    observations.rs           Rule composition and heading rotation
    plan.rs                   Lazy half-open spatial tile traversal
    mod.rs                    Search API, plans, and callbacks
  backend/
    cpu.rs                    CPU work scheduler and fast texture scan
    lifting.rs                Java offset prefix traversal
    gpu.rs / search.wgsl       wgpu texture kernel and dispatch
  cli/
    mod.rs                    Arguments, stdin, and backend selection
    report.rs                 Summaries, progress, and streamed matches
```

## Input to execution

1. `Search::parse` detects the format and decodes it. V2 JSON and TOML share the same serde structs. Legacy input follows its own validation path.
2. The compiler resolves each selected Minecraft rule, validates its observations, and builds shared `SearchSettings`. Legacy offsets retain their exact-match compatibility route.
3. The observation compiler rotates positions, face names, texture angles, and displacement codes for each heading. It groups observations by full relative block position. A group fails if any of its checks fail, and contributes at most one mismatch.
4. The executor streams matches through the library callbacks. Weighted face-only searches use compact per-block masks. Mixed jobs use the CPU group evaluator. Exact Java offset jobs can use the CPU lifting traversal to enumerate columns before evaluating height-dependent observations.

The CLI uses the public `search::Search` API and the scanner types under `backend`. Legacy `.conf` files enter through the same `Search::load` and `Search::parse` methods as schema v2 input.

## Face masks

Minecraft netherrack chooses one of 16 weighted models. The X rotation is `90 * (index % 4)` and the Y rotation is `90 * (index / 4)`. X is applied first. All faces of that block share the model index. The table in `rules/texture/models.rs` records the visible clockwise quarter-turn for each world face.

A `CompiledRotation` stores a signed 32-bit XYZ offset and a 16-bit acceptance mask. Bit `i` accepts sample `i`. The compiler intersects masks for multiple faces of the same block and sorts the remaining masks by the number of accepted indices. Empty masks become forced block errors for that heading.

Vanilla-3 takes the high two bits of the 16-way sample for a four-entry model. Vanilla-1, Vanilla-2, Sodium-1, and Sodium-2 use the low two bits. Bedrock samples rotations directly and uses bits 0 through 3. The GPU filter layout is four 32-bit words for the three offsets and the mask.

OptiFine Natural Textures looks up the default setting for the block and world face. It hashes the position and world face side in X, Z, Y order, with Java signed shifts and wrapping integer arithmetic. Each world face has its own eight-state mask for the low three hash bits. Opposite texture turns on up and down faces account for which side of the block the screenshot viewer sees.

## Scheduling and rule composition

`search::plan` maps a work index to a tile without allocating the entire sequence. A tile is repeated for each heading. The CPU scheduler gives each work item to one worker and serializes match and progress callbacks. The wgpu backend uses `16 × 1 × 16` workgroups with up to 32 heights per invocation. If its 262,144-result buffer fills, it retries the affected tile in smaller disjoint tiles.

`rules::offsets` computes the displacement seed at X/Z and the acceptable codes per axis. `backend::lifting` consumes those masks to prune low-bit prefixes, lifting each 16-bit X/Z pair to 28 bits within the search bounds. The combined evaluator also uses the masks directly when a job permits offset errors or exceeds the lifting bounds. [Standalone bit lifting reference](./fast_bit_lifting.rs)

`rules::gradient` derives the positional random streams for the bedrock floor and deepslate transition from the supplied seed. The combined evaluator uses those streams at the rotated observation position. [Minecraft Overworld rule data](https://mcasset.cloud/1.21.11/data/minecraft/worldgen/noise_settings/overworld.json)

To add a rule, put its sampling or predicate code under `rules/`, resolve its ID in the input compiler, then compile it into a check in `search/observations.rs`. CPU tile scheduling and block error counting are shared. A matching shader kernel and host layout are needed for wgpu acceleration.

## GUI integration

A GUI can collect and preview observations, generate schema v2 JSON or TOML, and pass it to `Search::parse`. Use `info`, `settings`, and the plan methods to populate the search preview. Call `scan_cpu` or pair `create_gpu` with `scan_gpu` on a background job. Forward match batches and progress callbacks to the UI thread and provide a cancellation callback that reads the UI's stop flag. Offset-only jobs expose unknown height through `SearchInfo::resolves_height`.
