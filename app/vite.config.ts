/// <reference types="vitest/config" />
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'
import { VitePWA } from 'vite-plugin-pwa'

export default defineConfig({
  plugins: [
    react(),
    // Makes Planted installable and work with no signal: every built file
    // (including the crop content bundled into the JS) is cached on first load.
    VitePWA({
      registerType: 'autoUpdate',
      workbox: { globPatterns: ['**/*.{js,css,html,svg,png,json}'] },
      includeAssets: ['icon.svg'],
      manifest: {
        name: 'Planted',
        short_name: 'Planted',
        description: 'Grow, track and pick fruit in The Bahamas — works offline.',
        start_url: '.',
        display: 'standalone',
        theme_color: '#2f6b3a',
        background_color: '#ffffff',
        icons: [
          { src: 'icon-192.png', sizes: '192x192', type: 'image/png' },
          { src: 'icon-512.png', sizes: '512x512', type: 'image/png' },
          { src: 'icon-512.png', sizes: '512x512', type: 'image/png', purpose: 'maskable' },
        ],
      },
    }),
  ],
  server: { fs: { allow: ['..'] } },
  test: {
    environment: 'jsdom',
    setupFiles: ['test/setup.ts'],
  },
})
