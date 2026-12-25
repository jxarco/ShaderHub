import { Link2, Lock, PencilLine, Trash2, X } from 'lucide-react';
import { useCallback, useState } from 'react';
import { useNavigate, useParams } from 'react-router';
import { toast } from 'sonner';
import { AuthorLink } from '@/components/author-link';
import { CollectionDialog } from '@/components/collection-dialog';
import { CommunityCard } from '@/components/community-card';
import { LoadFailed, Message } from '@/components/message';
import { OwnCard } from '@/components/own-shaders';
import { GRID, LoadingGrid } from '@/components/shader-grid';
import { Button } from '@/components/ui/button';
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from '@/components/ui/dialog';
import { accountProblem, type User } from '@/data/account';
import { changeCollection, collect, countShaders, deleteCollection, findCollection, loadShaders, shadersIn, type Collection, type CollectionDetails } from '@/data/collections';
import { listProfiles, type CommunityShader } from '@/data/community';
import { profilePath } from '@/data/profiles';
import { useRequest } from '@/hooks/use-request';
import { useSession } from '@/hooks/use-session';
import { NoticePage } from '@/pages/notice-page';

const MAIN = 'mx-auto w-full max-w-7xl px-4 pt-10 pb-16 lg:px-10';

export function CollectionPage() {
    const { id = '' } = useParams();
    const { status, user } = useSession();
    // Whether a private one can be seen depends on who is looking
    if (status === 'checking') return <Loading />;
    return <Opened key={`${id} ${user?.id}`} id={id} user={user} />;
}

const Loading = () => (
    <main className={MAIN}>
        <title>Collection - ShaderHub</title>
        <div aria-hidden className="mb-8 h-8 w-48 rounded-md bg-secondary motion-safe:animate-pulse" />
        <LoadingGrid />
    </main>
);

function Opened({ id, user }: { id: string; user: User | null }) {
    // The user is another object after each change of the account
    const load = useCallback(async () => {
        const [collection, shaders, profiles] = await Promise.all([findCollection(id, user), loadShaders(user), listProfiles()]);
        return { collection, shaders, author: profiles.find((profile) => profile.id === collection?.authorId) };
    }, [id, user?.id]);
    const { data, failed, retry } = useRequest(load);
    /** What it is after changing something here. */
    const [changed, setChanged] = useState<Collection | null>(null);
    if (failed) {
        return (
            <main className={MAIN}>
                <LoadFailed onRetry={retry} />
            </main>
        );
    }
    if (!data) return <Loading />;
    const collection = changed ?? data.collection;
    if (!collection) return <NoticePage title="There is no collection here" text="It may be private, or whoever made it may have deleted it." action={{ to: '/explore', label: 'Explore shaders' }} />;

    const owner = user && user.id === collection.authorId ? user : null;
    const shaders = shadersIn(collection, data.shaders);
    return (
        <main className={MAIN}>
            <title>{`${collection.name} - ShaderHub`}</title>
            <header className="mb-8 flex flex-wrap items-end justify-between gap-x-6 gap-y-4">
                <div className="min-w-0">
                    <h1 className="text-[32px] leading-tight font-semibold tracking-tight break-words">{collection.name}</h1>
                    <p className="mt-1 flex flex-wrap items-center gap-x-1.5 text-muted-foreground">
                        {!collection.isPublic && <Lock role="img" aria-label="Private" className="size-3.5" />}
                        {countShaders(shaders.length)} · by{' '}
                        <AuthorLink handle={owner?.profile?.handle ?? (data.author?.isPublic ? data.author.handle : null)} className="text-foreground">
                            {owner?.name ?? data.author?.name ?? 'Anonymous'}
                        </AuthorLink>
                    </p>
                </div>
                <Actions collection={collection} owner={owner} onChanged={setChanged} />
            </header>
            {shaders.length ? (
                <ul className={GRID}>
                    {shaders.map((shader) => (
                        <Card key={shader.id} shader={shader} collection={collection} owner={owner} onChanged={setChanged} />
                    ))}
                </ul>
            ) : (
                <Message title="It is empty" text={owner ? 'To add a shader, open it, and choose Add to a collection in its details.' : undefined} />
            )}
        </main>
    );
}

function Card({ shader, collection, owner, onChanged }: { shader: CommunityShader; collection: Collection; owner: User | null; onChanged: (collection: Collection) => void }) {
    const [busy, setBusy] = useState(false);
    if (!owner) return <CommunityCard shader={shader} />;
    const remove = async () => {
        if (busy) return;
        setBusy(true);
        try {
            onChanged(await collect(collection, shader.id, false));
        } catch (error) {
            toast.error('It could not be taken out', { description: accountProblem(error, 'save') });
            setBusy(false);
        }
    };
    const button = (
        <Button variant="ghost" size="icon" className="relative" aria-label={`Take ${shader.name} out`} title="Take it out" aria-disabled={busy} onClick={() => void remove()}>
            <X />
        </Button>
    );
    if (shader.isPublic) return <CommunityCard shader={shader}>{button}</CommunityCard>;
    return (
        <OwnCard user={owner} shader={shader}>
            {button}
        </OwnCard>
    );
}

function Actions({ collection, owner, onChanged }: { collection: Collection; owner: User | null; onChanged: (collection: Collection) => void }) {
    const navigate = useNavigate();
    const [editing, setEditing] = useState<CollectionDetails | null>(null);
    const [deleting, setDeleting] = useState(false);
    const [busy, setBusy] = useState(false);
    const copy = () =>
        navigator.clipboard.writeText(location.origin + location.pathname).then(
            () => toast('Link copied'),
            () => toast.error('The link could not be copied', { description: 'Copy it from the address of this page.' })
        );
    const remove = async () => {
        if (busy) return;
        setBusy(true);
        try {
            await deleteCollection(collection);
            toast(`${collection.name} deleted`);
            void navigate(owner?.profile ? `${profilePath(owner.profile.handle)}?tab=collections` : '/', { replace: true });
        } catch (error) {
            toast.error('It could not be deleted', { description: accountProblem(error, 'save') });
            setBusy(false);
        }
    };
    return (
        <div className="flex flex-wrap gap-2">
            {collection.isPublic && (
                <Button variant="outline" onClick={() => void copy()}>
                    <Link2 /> Copy link
                </Button>
            )}
            {owner && (
                <>
                    <Button variant="outline" onClick={() => setEditing({ name: collection.name, isPublic: collection.isPublic })}>
                        <PencilLine /> Edit
                    </Button>
                    <Button variant="outline" onClick={() => setDeleting(true)}>
                        <Trash2 /> Delete
                    </Button>
                    <CollectionDialog title="Edit collection" submit="Save collection" details={editing} onClose={() => setEditing(null)} onSubmit={async (details) => onChanged(await changeCollection(collection, details))} />
                    <Dialog open={deleting} onOpenChange={setDeleting}>
                        <DialogContent>
                            <DialogHeader>
                                <DialogTitle>Delete {collection.name}?</DialogTitle>
                                <DialogDescription>Only the list is deleted. Its shaders stay as they are.</DialogDescription>
                            </DialogHeader>
                            <DialogFooter>
                                <Button variant="outline" size="lg" onClick={() => setDeleting(false)}>
                                    Keep it
                                </Button>
                                <Button variant="destructive" size="lg" aria-disabled={busy} onClick={() => void remove()}>
                                    {busy ? 'Deleting it' : 'Delete it'}
                                </Button>
                            </DialogFooter>
                        </DialogContent>
                    </Dialog>
                </>
            )}
        </div>
    );
}
