// Starts vitest from an upper-case drive letter on Windows. `npm test` and `npm run test:watch` go through here.
//
// Drive letters are case-insensitive, but module URLs are not. Started from `c:\...` (how VS Code opens the
// folder), vitest's worker loads itself as file:///c:/... while test files import it as file:///C:/..., so
// each test gets a second, uninitialised copy of vitest and every file fails with
// "Cannot read properties of undefined (reading 'config')". Changing to the upper-case path first and loading
// vitest from it keeps both on the same URL. Arguments pass straight through (process.argv is untouched).

import path from "node:path";
import { pathToFileURL } from "node:url";

const root = process.cwd().replace(/^[a-z]:/, (d) => d.toUpperCase());
process.chdir(root);
await import(pathToFileURL(path.join(root, "node_modules", "vitest", "vitest.mjs")).href);
