import type { ReactNode } from 'react';
import { Link } from 'react-router';
import { AuthorLink } from '@/components/author-link';
import { LivePicture } from '@/components/live-picture';
import { openCommunityShader, type CommunityShader } from '@/data/community';
import type { Project } from '@/format/project';
import { useLivePreview } from '@/hooks/use-live-preview';

interface Props {
    shader: CommunityShader;
    /** How to get it to run. Without this, as anyone would. */
    load?: () => Promise<Project | null>;
    /** Instead of its author. */
    caption?: ReactNode;
    /** What can be done with it, at the end. */
    children?: ReactNode;
}

/** A shader from the community: opens in the editor, and its author leads to their page. */
export function CommunityCard({ shader, load, caption, children }: Props) {
    const { id, name, author, language, picture } = shader;
    const { active, handlers } = useLivePreview();
    return (
        <li className="relative flex min-w-0 flex-col gap-2.5" {...handlers}>
            <LivePicture picture={picture} active={active} load={load ?? (async () => (await openCommunityShader(id))?.project ?? null)} />
            <div className="flex items-center gap-2">
                <div className="min-w-0 flex-1">
                    {/* The link covers the whole card, and the author stays above it */}
                    <Link
                        to={`/shader/${id}`}
                        className="block truncate font-medium outline-none before:absolute before:inset-0 before:rounded-xl hover:underline hover:underline-offset-4 focus-visible:before:ring-3 focus-visible:before:ring-ring/50"
                    >
                        {name}
                    </Link>
                    {caption ? (
                        <div className="text-sm text-muted-foreground">{caption}</div>
                    ) : (
                        <AuthorLink handle={author.handle} className="relative inline-block max-w-full truncate align-top text-sm text-muted-foreground">
                            {author.name}
                        </AuthorLink>
                    )}
                </div>
                <span className="rounded-md border px-1.5 py-0.5 font-mono text-xs text-muted-foreground uppercase">{language}</span>
                {children}
            </div>
        </li>
    );
}
