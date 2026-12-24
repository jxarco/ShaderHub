import { Info } from 'lucide-react';
import { Link } from 'react-router';
import { AuthorLink } from '@/components/author-link';
import { Button } from '@/components/ui/button';
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover';
import type { CommunityShader } from '@/data/community';

/** Who made a shader, and what they say about it. */
export function ShaderDetails({ shader: { author, description, createdAt, likes, views, tags } }: { shader: CommunityShader }) {
    return (
        <Popover>
            <PopoverTrigger asChild>
                <Button variant="ghost" size="sm" className="min-w-0 text-muted-foreground">
                    <Info /> <span className="truncate">by {author.name}</span>
                </Button>
            </PopoverTrigger>
            <PopoverContent align="start" className="w-80 gap-3 p-4">
                <p className="break-words whitespace-pre-line">{description || 'Its author did not write a description.'}</p>
                <p className="text-muted-foreground">
                    {new Date(createdAt).toLocaleDateString('en', { dateStyle: 'medium' })} · {likes} {likes === 1 ? 'like' : 'likes'} · {views} {views === 1 ? 'view' : 'views'}
                </p>
                {tags.length > 0 && (
                    <ul className="flex flex-wrap gap-1.5">
                        {tags.map((tag) => (
                            <li key={tag}>
                                <Link to={`/explore?tag=${encodeURIComponent(tag)}`} className="block rounded-md border px-1.5 py-0.5 text-xs text-muted-foreground hover:text-foreground">
                                    {tag}
                                </Link>
                            </li>
                        ))}
                    </ul>
                )}
                {author.handle && (
                    <AuthorLink handle={author.handle} className="self-start underline">
                        More by {author.name}
                    </AuthorLink>
                )}
            </PopoverContent>
        </Popover>
    );
}
