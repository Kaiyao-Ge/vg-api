import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';
import { readFileSync } from 'node:fs';

const { base, sidebar } = JSON.parse(readFileSync('site.json', 'utf8'));
const repo = 'https://github.com/Kaiyao-Ge/vg-api';
export default defineConfig({
  site: 'https://kaiyao-ge.github.io',
  base,
  outDir: '../docs' + base,
  integrations: [starlight({
    title: 'VG',
    locales: { root: { label: 'English', lang: 'en' }, 'zh': { label: '简体中文', lang: 'zh-CN' } },
    components: { SiteTitle: './src/SiteTitle.astro' },
    favicon: '/vg.svg',
    customCss: ['./style.css'],
    social: [
      { icon: 'github', label: 'GitHub', href: repo },
      { icon: 'download', label: 'Releases', href: repo + '/releases' },
      { icon: 'information', label: 'Issues', href: repo + '/issues' },
    ],
    sidebar,
    pagefind: { index: { excludeSelectors: ['.process details'] } },
  })],
});
