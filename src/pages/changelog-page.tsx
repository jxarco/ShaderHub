import { C } from '@/docs/blocks';
import type { Chapter, Section } from '@/docs/contents';
import { DocsLayout } from '@/docs/docs-layout';
import { RELEASES, type Release } from '@/docs/releases';

const chapters: Chapter[] = RELEASES.map(({ version, changes }) => ({ id: `v${version.replace(/[^\d.]+/g, '-')}`, title: version, Body: () => <Changes changes={changes} /> }));
const rewrite = chapters.findIndex(({ title }) => title === '1.0') + 1;

/** A line marks where ShaderHub was written again, from 0.18.1 to 1.0. */
const SECTIONS: Section[] = [
    { id: 'since-1.0', title: null, chapters: chapters.slice(0, rewrite) },
    { id: 'before-1.0', title: null, chapters: chapters.slice(rewrite) }
];

export function ChangelogPage() {
    return <DocsLayout title="Changelog" intro={<p>What each release of ShaderHub changed.</p>} sections={SECTIONS} />;
}

function Changes({ changes }: Pick<Release, 'changes'>) {
    return (
        <dl className="grid gap-x-6 gap-y-1 sm:grid-cols-[130px_minmax(0,1fr)] sm:gap-y-2.5">
            {changes.map(([topic, text]) => (
                <div key={topic} className="contents">
                    <dt className="font-medium max-sm:mt-2">{topic}</dt>
                    <dd className="text-muted-foreground">{text.split('`').map((part, i) => (i % 2 ? <C key={i}>{part}</C> : part))}</dd>
                </div>
            ))}
        </dl>
    );
}
