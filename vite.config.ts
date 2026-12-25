import { fileURLToPath } from 'node:url';
import tailwindcss from '@tailwindcss/vite';
import react from '@vitejs/plugin-react';
import { defineConfig } from 'vitest/config';

export default defineConfig({
    plugins: [react(), tailwindcss()],
    resolve: { alias: { '@': fileURLToPath(new URL('./src', import.meta.url)) } },
    // The site, and what goes inside of other pages, which has to be light
    build: { rolldownOptions: { input: ['index.html', 'embed/index.html'] } },
    // legacy/ has its own HTML files: keep Vite and Vitest out of it
    optimizeDeps: { entries: ['index.html', 'embed/index.html'] },
    test: { include: ['{src,functions}/**/*.test.ts'] }
});
