// @ts-check

import mdx from '@astrojs/mdx';
import sitemap from '@astrojs/sitemap';
import expressiveCode from 'astro-expressive-code';
import { defineConfig, fontProviders } from 'astro/config';

const inter = (weight) => ({
	src: [`./node_modules/@fontsource/inter/files/inter-latin-${weight}-normal.woff2`],
	weight,
	style: 'normal',
	display: 'swap',
});
const jetbrainsMono = (weight) => ({
	src: [`./node_modules/@fontsource/jetbrains-mono/files/jetbrains-mono-latin-${weight}-normal.woff2`],
	weight,
	style: 'normal',
	display: 'swap',
});

// https://astro.build/config
export default defineConfig({
	site: 'https://subee.dev',
	integrations: [
		// Must come before mdx() so it also handles code blocks in .mdx files.
		expressiveCode({
			themes: ['github-dark', 'github-light'],
			// Follow the site's theme: <html data-theme="light|dark">, falling back to the OS setting.
			themeCssSelector: (theme) => `[data-theme='${theme.type}']`,
			useDarkModeMediaQuery: true,
			defaultProps: { wrap: false },
			styleOverrides: {
				codeFontFamily:
					"var(--font-mono), 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace",
				codeFontSize: '0.85rem',
				codeLineHeight: '1.6',
				borderRadius: '10px',
				borderWidth: '1px',
				borderColor: 'var(--border)',
				uiFontFamily: 'var(--font-sans)',
				frames: {
					shadowColor: 'transparent',
				},
			},
		}),
		mdx(),
		sitemap(),
	],
	fonts: [
		{
			provider: fontProviders.local(),
			name: 'Inter',
			cssVariable: '--font-inter',
			fallbacks: ['system-ui', 'sans-serif'],
			options: { variants: [inter(400), inter(600), inter(700)] },
		},
		{
			provider: fontProviders.local(),
			name: 'JetBrains Mono',
			cssVariable: '--font-jetbrains-mono',
			fallbacks: ['monospace'],
			options: { variants: [jetbrainsMono(400), jetbrainsMono(600)] },
		},
	],
});
