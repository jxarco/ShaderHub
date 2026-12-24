import { AuthorLink } from '@/components/author-link';
import { RichText } from '@/components/rich-text';
import { Button } from '@/components/ui/button';
import { UserAvatar } from '@/components/user-avatar';
import type { Comment, Thread } from '@/data/comments';

interface Props {
    /** Null while they load. */
    threads: Thread[] | null;
    failed: boolean;
    onRetry: () => void;
}

export function Comments({ threads, failed, onRetry }: Props) {
    if (failed) {
        return (
            <div className="grid justify-items-start gap-3">
                <p>The comments could not be loaded.</p>
                <Button variant="outline" size="sm" onClick={onRetry}>
                    Try again
                </Button>
            </div>
        );
    }
    if (!threads) return <p className="text-muted-foreground">Loading the comments</p>;
    return (
        <>
            {threads.length > 0 ? (
                <ul className="grid gap-5">
                    {threads.map(({ replies, ...comment }) => (
                        <li key={comment.id}>
                            <CommentText comment={comment} />
                            {replies.length > 0 && (
                                <ul aria-label="Replies" className="mt-3.5 ml-3 grid gap-3.5 border-l pl-5">
                                    {replies.map((reply) => (
                                        <li key={reply.id}>
                                            <CommentText comment={reply} />
                                        </li>
                                    ))}
                                </ul>
                            )}
                        </li>
                    ))}
                </ul>
            ) : (
                <p>Nobody has commented yet.</p>
            )}
            <p className="mt-4 border-t pt-3 text-muted-foreground">You will be able to comment when this version has accounts.</p>
        </>
    );
}

function CommentText({ comment: { author, text, createdAt } }: { comment: Comment }) {
    return (
        <article className="flex gap-2.5">
            <UserAvatar name={author.name} picture={author.avatar} className="size-6" textClassName="text-[10px]" />
            <div className="min-w-0 flex-1">
                <p className="flex flex-wrap items-baseline gap-x-2">
                    <AuthorLink handle={author.handle} className="min-w-0 truncate font-medium">
                        {author.name}
                    </AuthorLink>
                    <time dateTime={createdAt} className="text-xs text-muted-foreground">
                        {new Date(createdAt).toLocaleDateString('en', { dateStyle: 'medium' })}
                    </time>
                </p>
                <RichText source={text} />
            </div>
        </article>
    );
}
