import { Info, ListPlus, MessageCircle } from 'lucide-react';
import { useCallback, useState } from 'react';
import { Link } from 'react-router';
import { AuthorLink } from '@/components/author-link';
import { CollectDialog } from '@/components/collect-dialog';
import { RichText } from '@/components/rich-text';
import { SignInDialog } from '@/components/sign-in-dialog';
import { Button } from '@/components/ui/button';
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { countComments } from '@/data/comments';
import type { CommunityShader } from '@/data/community';
import { listComments } from '@/data/interactions';
import { plainText } from '@/format/rich-text';
import { useRequest } from '@/hooks/use-request';
import { useSession } from '@/hooks/use-session';
import { Comments } from './comments';

/** Who made a shader, what they say about it, and what others answer. */
export function ShaderDetails({ shader, own = false }: { shader: CommunityShader; own?: boolean }) {
    const { id, author, isPublic } = shader;
    const load = useCallback(() => listComments({ id, isPublic }), [id, isPublic]);
    const { data: threads, failed, retry, refresh } = useRequest(load);
    const count = threads ? countComments(threads) : 0;
    return (
        <Popover>
            <PopoverTrigger asChild>
                <Button variant="ghost" size="sm" className="min-w-0 text-muted-foreground">
                    <Info /> <span className="truncate max-sm:sr-only">{own ? 'Details' : `by ${author.name}`}</span>
                    {count > 0 && (
                        <span className="flex items-center gap-1 pl-1 tabular-nums">
                            <MessageCircle aria-hidden /> {count}
                            <span className="sr-only">{count === 1 ? 'comment' : 'comments'}</span>
                        </span>
                    )}
                </Button>
            </PopoverTrigger>
            <PopoverContent align="start" collisionPadding={12} className="max-h-(--radix-popover-content-available-height) w-96 max-w-[calc(100vw-24px)] p-0">
                <Tabs defaultValue="details" className="min-h-0 gap-0">
                    <TabsList className="mx-4 mt-4 shrink-0">
                        <TabsTrigger value="details" className="px-2.5">
                            Details
                        </TabsTrigger>
                        <TabsTrigger value="comments" className="px-2.5">
                            Comments {count > 0 && <span className="text-muted-foreground tabular-nums">{count}</span>}
                        </TabsTrigger>
                    </TabsList>
                    <TabsContent value="details" className="grid gap-3 overflow-y-auto p-4">
                        <Details shader={shader} own={own} />
                    </TabsContent>
                    <TabsContent value="comments" className="max-h-96 overflow-y-auto p-4">
                        <Comments shaderId={id} threads={threads} failed={failed} onRetry={retry} onChanged={refresh} />
                    </TabsContent>
                </Tabs>
            </PopoverContent>
        </Popover>
    );
}

function Details({ shader, own }: { shader: CommunityShader; own: boolean }) {
    const { author, description, createdAt, likes, views, tags } = shader;
    return (
        <>
            {plainText(description) ? <RichText source={description} /> : <p>It has no description.</p>}
            <p className="text-muted-foreground">
                {new Date(createdAt).toLocaleDateString('en', { dateStyle: 'medium' })} ·{' '}
                {/* The others have a button that says it */}
                {own && `${likes} ${likes === 1 ? 'like' : 'likes'} · `}
                {views} {views === 1 ? 'view' : 'views'}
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
            {author.handle ? (
                <AuthorLink handle={author.handle} className="justify-self-start underline">
                    More by {author.name}
                </AuthorLink>
            ) : (
                !own && <p>By {author.name}</p>
            )}
            <Collect shader={shader} />
        </>
    );
}

function Collect({ shader }: { shader: CommunityShader }) {
    const { user } = useSession();
    const [open, setOpen] = useState(false);
    return (
        <>
            <Button variant="outline" size="sm" className="justify-self-start" onClick={() => setOpen(true)}>
                <ListPlus /> Add to a collection
            </Button>
            {/* After signing in, it goes on with the collections */}
            {user ? <CollectDialog user={user} shader={open ? shader : null} onClose={() => setOpen(false)} /> : <SignInDialog open={open} onOpenChange={setOpen} />}
        </>
    );
}
