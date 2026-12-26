import { Eye, Heart, type LucideIcon } from 'lucide-react';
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
    const { id, name, author, language, picture, likes, views } = shader;
    const { active, handlers } = useLivePreview();
    return (
        <li className="relative flex min-w-0 flex-col gap-2.5" {...handlers}>
            <LivePicture picture={picture} active={active} load={load ?? (async () => (await openCommunityShader(id))?.project ?? null)} />
            <div className="flex items-center gap-2">
                <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-2">
                        {/* The link covers the whole card, and the author stays above it */}
                        <Link
                            to={`/shader/${id}`}
                            className="min-w-0 flex-1 truncate font-medium outline-none before:absolute before:inset-0 before:rounded-xl hover:underline hover:underline-offset-4 focus-visible:before:ring-3 focus-visible:before:ring-ring/50"
                        >
                            {name}
                        </Link>
                        <span className="rounded-md border px-1.5 py-0.5 font-mono text-xs text-muted-foreground uppercase">{language}</span>
                    </div>
                    <div className="mt-0.5 flex items-center gap-3 text-sm text-muted-foreground">
                        <div className="flex min-w-0 flex-1">
                            {caption ?? (
                                <AuthorLink handle={author.handle} className="relative truncate">
                                    {author.name}
                                </AuthorLink>
                            )}
                        </div>
                        <Count icon={Heart} value={likes} one="like" many="likes" />
                        <Count icon={Eye} value={views} one="view" many="views" />
                    </div>
                </div>
                {children}
            </div>
        </li>
    );
}

const COMPACT = new Intl.NumberFormat('en', { notation: 'compact' });

/** Nothing while it is zero: a new shader does not need to say that nobody has seen it. */
function Count({ icon: Icon, value, one, many }: { icon: LucideIcon; value: number; one: string; many: string }) {
    if (!value) return null;
    return (
        <span className="flex shrink-0 items-center gap-1 text-xs tabular-nums">
            <Icon aria-hidden className="size-3.5" />
            {COMPACT.format(value)}
            <span className="sr-only">{value === 1 ? one : many}</span>
        </span>
    );
}
