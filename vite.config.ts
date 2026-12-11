import { defineConfig } from 'vite';
import { datasetFiles } from './dataset-files.mjs';

export default defineConfig({
  // Meyda is first used by the lazy worker. Pre-bundle it so training cannot reload the page.
  optimizeDeps: { include: ['meyda'] },
  plugins: [datasetFiles()],
  server: {
    fs: { deny: ['.env', '.env.*', '*.{crt,pem}', '**/.git/**', '**/dataset/**'] },
    watch: { ignored: '**/dataset/**' },
  },
});
