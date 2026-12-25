import { useEffect, useId, useRef, useState, type ReactNode } from 'react';
import { Link } from 'react-router';
import { toast } from 'sonner';
import { AuthorLink } from '@/components/author-link';
import { Form } from '@/components/form';
import { RichText } from '@/components/rich-text';
import { SignInDialog } from '@/components/sign-in-dialog';
import { Button } from '@/components/ui/button';
import { Label } from '@/components/ui/label';
import { Textarea } from '@/components/ui/textarea';
import { UserAvatar } from '@/components/user-avatar';
import { UsernameDialog } from '@/components/username-dialog';
import { accountProblem, type User } from '@/data/account';
import { COMMENT_LENGTH, type Comment, type Thread } from '@/data/comments';
import { comment, deleteComment } from '@/data/interactions';
import { useSession } from '@/hooks/use-session';

interface Props {
    shaderId: string;
    /** Null while they load. */
    threads: Thread[] | null;
    failed: boolean;
    onRetry: () => void;
    /** Someone wrote or deleted something here. */
    onChanged: () => void;
}

/** Who can write: someone with a name that others can see, and an email that is theirs. */
const canWrite = (user: User | null): user is User => user !== null && user.verified && !user.needsHandle;

export function Comments({ shaderId, threads, failed, onRetry, onChanged }: Props) {
    const { user } = useSession();
    /** The comment being answered. */
    const [answering, setAnswering] = useState<string | null>(null);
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
        <div className="grid gap-5">
            {canWrite(user) ? <WriteForm label="Your comment" submit="Comment" onSend={(text) => comment(shaderId, text)} onDone={onChanged} /> : <BeforeWriting />}
            {threads.length > 0 ? (
                <ul className="grid gap-5">
                    {threads.map(({ replies, ...first }) => (
                        <li key={first.id}>
                            <CommentText comment={first} own={first.author.id === user?.id} answers={replies.length} onDeleted={onChanged}>
                                {canWrite(user) && (
                                    <Button variant="link" size="sm" className="h-auto p-0 text-muted-foreground" aria-expanded={answering === first.id} onClick={() => setAnswering(answering === first.id ? null : first.id)}>
                                        Reply
                                    </Button>
                                )}
                            </CommentText>
                            {(replies.length > 0 || answering === first.id) && (
                                <div className="mt-3.5 ml-3 grid gap-3.5 border-l pl-5">
                                    {replies.length > 0 && (
                                        <ul aria-label="Replies" className="grid gap-3.5">
                                            {replies.map((reply) => (
                                                <li key={reply.id}>
                                                    <CommentText comment={reply} own={reply.author.id === user?.id} onDeleted={onChanged} />
                                                </li>
                                            ))}
                                        </ul>
                                    )}
                                    {answering === first.id && canWrite(user) && (
                                        <WriteForm
                                            label={`Your reply to ${first.author.name}`}
                                            submit="Reply"
                                            autoFocus
                                            onSend={(text) => comment(shaderId, text, first.id)}
                                            onDone={() => {
                                                setAnswering(null);
                                                onChanged();
                                            }}
                                        />
                                    )}
                                </div>
                            )}
                        </li>
                    ))}
                </ul>
            ) : (
                <p>Nobody has commented yet.</p>
            )}
        </div>
    );
}

function WriteForm({ label, submit, autoFocus, onSend, onDone }: { label: string; submit: string; autoFocus?: boolean; onSend: (text: string) => Promise<unknown>; onDone: () => void }) {
    const id = useId();
    return (
        <Form
            submit={submit}
            working="Sending it"
            small
            explain={(error) => accountProblem(error, 'save')}
            onSubmit={async (value, form) => {
                await onSend(value('text'));
                form.reset();
                onDone();
            }}
        >
            <div className="grid gap-2">
                <Label htmlFor={id}>{label}</Label>
                <Textarea id={id} name="text" required maxLength={COMMENT_LENGTH} autoFocus={autoFocus} aria-describedby={`${id}-hint`} />
                <p id={`${id}-hint`} className="text-xs text-muted-foreground">
                    It can have links, **bold**, *italic* and @names
                </p>
            </div>
        </Form>
    );
}

/** What is missing to be able to write. */
function BeforeWriting() {
    const { status, user } = useSession();
    const [open, setOpen] = useState(false);
    if (status === 'checking') return null;
    if (user && !user.verified && !user.needsHandle) {
        return (
            <p className="text-muted-foreground">
                To comment, first confirm your email. The link is in your inbox, and you can ask for a new one in{' '}
                <Link to="/account" className="underline underline-offset-4 hover:no-underline">
                    your account
                </Link>
                .
            </p>
        );
    }
    return (
        <>
            <Button variant="outline" size="sm" className="justify-self-start" onClick={() => setOpen(true)}>
                {user ? 'Choose a username to comment' : 'Sign in to comment'}
            </Button>
            {user ? <UsernameDialog open={open} onOpenChange={setOpen} /> : <SignInDialog open={open} onOpenChange={setOpen} />}
        </>
    );
}

interface CommentProps {
    comment: Comment;
    own: boolean;
    /** They are deleted with it. */
    answers?: number;
    onDeleted: () => void;
    /** What else can be done with it. */
    children?: ReactNode;
}

function CommentText({ comment: { id, author, text, createdAt }, own, answers = 0, onDeleted, children }: CommentProps) {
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
                <div className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-1 empty:hidden">
                    {children}
                    {own && <DeleteComment id={id} answers={answers} onDeleted={onDeleted} />}
                </div>
            </div>
        </article>
    );
}

/** Asks in the same place, because it cannot come back. */
function DeleteComment({ id, answers, onDeleted }: { id: string; answers: number; onDeleted: () => void }) {
    const [asking, setAsking] = useState(false);
    const [busy, setBusy] = useState(false);
    const sure = useRef<HTMLButtonElement>(null);
    useEffect(() => {
        if (asking) sure.current?.focus();
    }, [asking]);
    const remove = async () => {
        if (busy) return;
        setBusy(true);
        try {
            await deleteComment(id);
            onDeleted();
        } catch (error) {
            toast.error('It could not be deleted', { description: accountProblem(error, 'save') });
            setAsking(false);
            setBusy(false);
        }
    };
    if (!asking) {
        return (
            <Button variant="link" size="sm" className="h-auto p-0 text-muted-foreground" onClick={() => setAsking(true)}>
                Delete
            </Button>
        );
    }
    return (
        <>
            <Button ref={sure} variant="link" size="sm" className="h-auto p-0 text-destructive" aria-disabled={busy} onClick={() => void remove()}>
                {busy ? 'Deleting it' : answers ? `Delete it with its ${answers === 1 ? 'reply' : `${answers} replies`}` : 'Delete it for good'}
            </Button>
            {!busy && (
                <Button variant="link" size="sm" className="h-auto p-0 text-muted-foreground" onClick={() => setAsking(false)}>
                    Keep it
                </Button>
            )}
        </>
    );
}
