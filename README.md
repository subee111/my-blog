# Subee.dev

Source for [subee.dev](https://subee.dev): practical, tested tutorials on RAG, LLMs and AI engineering.

Built with Astro as a fully static site and deployed to Cloudflare Workers (static assets).

## Commands

| Command           | Action                                   |
| :---------------- | :--------------------------------------- |
| `npm install`     | Install dependencies                     |
| `npm run dev`     | Start the local dev server               |
| `npm run build`   | Build the site to `./dist/`              |
| `npm run preview` | Preview the production build locally     |

## Writing posts

Add Markdown or MDX files to `src/content/blog/`. Frontmatter must match the schema in
`src/content.config.ts` (`title`, `description`, `pubDate`, optional `updatedDate`, optional local
`heroImage` in `src/assets/`).
