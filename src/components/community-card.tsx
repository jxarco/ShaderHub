import { Link } from 'react-router';
import type { CommunityShader } from '@/data/community';

/** A shader from the community: opens in the editor, and its author leads to the rest of theirs. */
export function CommunityCard({ shader }: { shader: CommunityShader }) {
    const { id, name, author, language, picture } = shader;
    return (
        <li className="relative flex min-w-0 flex-col gap-2.5">
            {picture ? <img src={picture} alt="" loading="lazy" className="aspect-video w-full rounded-xl bg-secondary object-cover" /> : <div className="aspect-video rounded-xl bg-secondary" />}
            <div className="flex items-center gap-2">
                <div className="min-w-0 flex-1">
                    {/* The link covers the whole card, and the author stays above it */}
                    <Link
                        to={`/shader/${id}`}
                        className="block truncate font-medium outline-none before:absolute before:inset-0 before:rounded-xl hover:underline hover:underline-offset-4 focus-visible:before:ring-3 focus-visible:before:ring-ring/50"
                    >
                        {name}
                    </Link>
                    <Link
                        to={`/explore?author=${encodeURIComponent(author.id)}`}
                        className="relative inline-block max-w-full truncate align-top text-sm text-muted-foreground outline-none hover:text-foreground hover:underline hover:underline-offset-4 focus-visible:ring-3 focus-visible:ring-ring/50"
                    >
                        {author.name}
                    </Link>
                </div>
                <span className="rounded-md border px-1.5 py-0.5 font-mono text-xs text-muted-foreground uppercase">{language}</span>
            </div>
        </li>
    );
}
