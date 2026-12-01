// The structured data (schema.org JSON-LD) of the homepage: the software, the paper and the models. Read from its
// index.html, so the documentation carries the same graph and the two never drift apart.
import fs from 'node:fs';
import path from 'node:path';

const html = fs.readFileSync(path.resolve(process.cwd(), 'public/index.html'), 'utf8');
const block = html.match(/<script type="application\/ld\+json">([\s\S]*?)<\/script>/);
if (!block) throw new Error('structured: the homepage has no <script type="application/ld+json">');

/** The parsed graph (it must parse: a broken block fails the build). */
export const graph = JSON.parse(block[1]);

/** The graph as one line, ready for a <script type="application/ld+json">. */
export const jsonLd = JSON.stringify(graph).replace(/</g, '\\u003c');

const byType = (t) => graph['@graph'].find((n) => n['@type'] === t);
/** The paper and the software, for the text files built from them. */
export const paper = byType('ScholarlyArticle');
export const software = byType('SoftwareSourceCode');
export const models = byType('Collection');

// The documentation pages that are essays, by slug, with the date each was first written. Such a page carries the
// graph above plus one Article node by the paper's authors that cites the paper.
const ARTICLES = { why: { datePublished: '2026-12-01' } };

/** The graph of one documentation page as one line: the shared graph, plus its Article node if it is an essay. */
export function pageJsonLd(slug, url, title, description) {
	const a = ARTICLES[slug];
	if (!a) return jsonLd;
	const article = {
		'@type': 'Article',
		'@id': `${url}#article`,
		headline: title,
		description,
		author: paper.author,
		datePublished: a.datePublished,
		inLanguage: 'en',
		url,
		mainEntityOfPage: url,
		about: { '@id': software['@id'] },
		citation: { '@id': paper['@id'] },
	};
	return JSON.stringify({ ...graph, '@graph': [...graph['@graph'], article] }).replace(/</g, '\\u003c');
}
