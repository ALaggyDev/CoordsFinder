# CoordsFinder codebase guide

CoordsFinder compiles screenshot observations into a search over coordinates and headings. Each rule directory owns its observation types, compiler, and matching code. The search coordinator builds jobs from rule outputs and combines their results.

```text
src/
  config/
    legacy.rs                 Java-only .conf compatibility
    schema_v2.rs              Serde TOML and JSON input types
    mod.rs                    Shared ranges and search settings
  rules/
    gradient/
      mod.rs                  Observation compilation and boundary evaluator
      overworld.rs            Java positional RNG setup and rolls
    offsets/
      mod.rs                  Observation compilation and offset checks
      lifting.rs              Exact offset compilation and column traversal
      legacy.rs               Legacy offset rows
    texture/
      mod.rs                  Texture rule selection and check compilation
      faces.rs                Shared observation types and heading transforms
      optifine/               Natural Textures masks and matching
      weighted/
        mod.rs                Vanilla, Sodium, and Bedrock mask compilation
        sampler.rs            Model index sampling
        models.rs             Weighted model orientation tables
        constraints.rs        Legacy mask preparation and warnings
        legacy.rs             Legacy numeric texture rows and compilation
  search/
    compile.rs                Formats, shared settings, and rule compilation
    checks.rs                 Shared check grouping and CPU evaluation
    work.rs                   Tiled and lifted candidate work sources
    engine.rs                 Coordinator for CPU plans, warnings, and lifting
    gpu.rs / gpu.wgsl         Generic GPU filter lowering, dispatch, and shader
    plan.rs                   Spatial tile traversal and plan summaries
    mod.rs                    Public search API
  backend/
    cpu.rs                    CPU work scheduling and callback serialization
    gpu.rs                    wgpu device lifecycle and buffer readback
  cli/
    mod.rs                    Command options, dispatch, and config input
    report.rs                 Terminal styles, configuration, and plan summaries
    results.rs                Streamed table and JSONL matches
    scan.rs                   Backend selection, cancellation, and progress
    wizard.rs                 Interactive launcher and scan setup
```

## Input to execution

1. `Search::parse` detects the format and decodes it. V2 JSON and TOML share the same serde structs. Legacy input follows its own validation path.
2. The coordinator builds `SearchSettings` and passes each observation family to its rule compiler. Each compiler validates its algorithm and produces checks for the requested headings; rule modules do not own scan loops.
3. All checks are merged into one `CheckSet`. Checks at the same observation position are grouped, and every failing block contributes at most one mismatch across all rule families.
4. The coordinator selects a work source: spatial tiles or an exact bit-lifting column traversal. CPU plans evaluate the shared checks directly. The generic GPU backend lowers checks into compact storage-buffer descriptors and evaluates them in the shader.

The CLI uses the public `search::Search` API and the scanner types under `backend`. Legacy `.conf` files enter through the same `Search::load` and `Search::parse` methods as schema v2 input.

## Face masks

Minecraft netherrack chooses one of 16 weighted models. The X rotation is `90 * (index % 4)` and the Y rotation is `90 * (index / 4)`. X is applied first. All faces of that block share the model index. The table in `rules/texture/weighted/models.rs` records the visible clockwise quarter-turn for each world face.

A `CompiledRotation` stores a signed 32-bit XYZ offset and a 16-bit acceptance mask. Bit `i` accepts sample `i`. The compiler intersects masks for multiple faces of the same block and sorts the remaining masks by the number of accepted indices. Empty masks become forced block errors for that heading.

Vanilla-3 takes the high two bits of the 16-way sample for a four-entry model. Vanilla-1, Vanilla-2, Sodium-1, and Sodium-2 use the low two bits. Bedrock returns raw rotation IDs 0 through 3 and uses bits 0 through 3; `visible_four_way` maps embedded Bedrock IDs 2 and 3 to clockwise turns 270° and 180° so the editor-facing `turn` values stay in Java order. The GPU filter layout is four 32-bit words for the three offsets and the mask.

OptiFine Natural Textures looks up the default setting for the block and world face. It hashes the position and world face side in X, Z, Y order, with Java signed shifts and wrapping integer arithmetic. Each world face has its own eight-state mask for the low three hash bits. Opposite texture turns on up and down faces account for which side of the block the screenshot viewer sees.

## Scheduling and rule composition

`search::plan` maps a work index to a tile without allocating the entire sequence. A tile is repeated for each heading. `search::work` wraps either tiled traversal or a lifting plan as a work source, and `search::engine` drives both through the shared check evaluator. The CPU scheduler serializes match and progress callbacks. The GPU runner opens the adapter through the shared wgpu device code and uses `16 × 1 × 16` workgroups with up to 32 heights per invocation. It uploads one compact tagged filter stream per direction and evaluates weighted textures, OptiFine, offsets, and gradients in one pass. If its 262,144-result buffer fills, it retries the affected tile in smaller disjoint tiles.

`rules::offsets` owns the displacement seed, the acceptable codes per axis, and the lifting plan. The lifting plan prunes low-bit prefixes as it extends each 16-bit X/Z pair to 28 bits within the search bounds. For jobs that permit offset errors or exceed the lifting bounds, compiled offset checks evaluate candidate positions directly. [Standalone bit lifting reference](./fast_bit_lifting.rs)

`rules::gradient` validates the edition, rule ID, world seed, and materials. It compiles the selected boundary into one positional RNG evaluator, its solid layer, transition cutoffs, and checks at relative observation positions. Matching evaluates each check at the resulting absolute world Y, so gradient observations constrain candidate origin height. With no error budget, the coordinator intersects `search.y_range` with the feasible origin Y range from the gradient checks. The shared evaluator and GPU filter program both use these same compiled checks. [Minecraft Overworld rule data](https://mcasset.cloud/1.21.11/data/minecraft/worldgen/noise_settings/overworld.json)

A new algorithm for an existing observation family can be implemented in that family's directory. Its compiler selects the algorithm and prepares checks. A new observation family also needs an entry in the input document and a dispatch arm in the shared evaluator. Rule-specific acceleration belongs alongside the rule's compiler and checks.

## GUI integration

A GUI can collect and preview observations, generate schema v2 JSON or TOML, and pass it to `Search::parse`. Use `info` and `settings` for the search preview. Call `prepare_cpu` or `prepare_gpu` to get a plan and its work totals and progress units without opening an adapter. On a background job, call `scan` on that plan. For a GPU plan, call `open` first to create its scanner. Forward match batches and progress callbacks to the UI thread and provide a cancellation callback that reads the UI's stop flag. Offset-only jobs expose unknown height through `SearchInfo::resolves_height`.
