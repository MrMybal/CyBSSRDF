# Rebuild the CyBSSRDF manual

The reader and compiler come from [CyDoc v0.2.0](https://github.com/MrMybal/CyDoc/tree/v0.2.0), commit `dd4e7dd2e0372871ae4540d6fb4d4508b0be5924`. The version in `cydoc.config.json` identifies **CyBSSRDF 0.1.0**. The C++ build and the exported reader require no Node.js installation.

Use Node.js 22 or newer and Git. From this directory, prepare a fresh tool checkout once.

```sh
git clone --branch v0.2.0 --depth 1 https://github.com/MrMybal/CyDoc.git internal/cydoc
git -C internal/cydoc rev-parse HEAD
npm ci --prefix internal/cydoc
node internal/cydoc/node_modules/typescript/bin/tsc -p internal/cydoc/tsconfig.json
```

Verify the commit against the hash above. Use the checked-out CLI with its compiled TypeScript modules and locked dependencies.

```sh
node internal/cydoc/tools/cli.mjs build cydoc.config.json
node internal/cydoc/tools/cli.mjs check cydoc.config.json
```

Both commands write `../Documentation/`. Edit the English sources first. Preserve page, heading and media IDs and keep the French `sourceRevision` synchronized with the English `revision`. Rebuild and commit the complete export, including notices, alongside its Markdown and image sources. Open [the reader](../Documentation/Documentation.html#/en/overview) directly from disk to check both languages.

The PNGs preserve the RGB pixels from `cybssrdf-bench --dump-images build/manual-renders --spp 4 --dump-width 640` in the Vulkan Release build. Keep raw PPMs, temporary files and tooling out of the export.
