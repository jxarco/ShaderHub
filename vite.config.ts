import { fileURLToPath } from 'node:url';
import tailwindcss from '@tailwindcss/vite';
import react from '@vitejs/plugin-react';
import { defineConfig } from 'vitest/config';

export default defineConfig({
    plugins: [react(), tailwindcss()],
    resolve: { alias: { '@': fileURLToPath(new URL('./src', import.meta.url)) } },
    // legacy/ has its own HTML files: keep Vite and Vitest out of it
    optimizeDeps: { entries: ['index.html'] },
    test: { include: ['{src,functions}/**/*.test.ts'] }
});
