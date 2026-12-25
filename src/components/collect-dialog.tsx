import { Globe, Lock } from 'lucide-react';
import { useCallback, useState } from 'react';
import { toast } from 'sonner';
import { Field, Form } from '@/components/form';
import { Button } from '@/components/ui/button';
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog';
import { accountProblem, type User } from '@/data/account';
import { COLLECTION_NAME_LENGTH } from '@/data/collection-limits';
import { collect, createCollection, listCollections, type Collection } from '@/data/collections';
import type { CommunityShader } from '@/data/community';
import { useRequest } from '@/hooks/use-request';

/** Chooses the collections of whoever is signed in that have a shader. It is open while there is one. */
export function CollectDialog({ user, shader, onClose }: { user: User; shader: CommunityShader | null; onClose: () => void }) {
    return (
        <Dialog open={shader !== null} onOpenChange={(open) => !open && onClose()}>
            <DialogContent className="max-h-[calc(100dvh-2rem)] gap-5 overflow-y-auto p-5">
                <DialogHeader>
                    <DialogTitle>Add to a collection</DialogTitle>
                    <DialogDescription>A shader can be in as many as you want. {shader?.name} is in the ones that are marked.</DialogDescription>
                </DialogHeader>
                {shader && <Collections userId={user.id} shaderId={shader.id} />}
            </DialogContent>
        </Dialog>
    );
}

function Collections({ userId, shaderId }: { userId: string; shaderId: string }) {
    const { data, failed, retry } = useRequest(useCallback(() => listCollections(userId, true), [userId]));
    /** The ones that changed after loading. */
    const [changed, setChanged] = useState<Collection[]>([]);
    const put = (collection: Collection) => setChanged((before) => [...before.filter(({ id }) => id !== collection.id), collection]);

    if (failed) {
        return (
            <div className="grid justify-items-start gap-3">
                <p>Your collections could not be loaded.</p>
                <Button variant="outline" onClick={retry}>
                    Try again
                </Button>
            </div>
        );
    }
    if (!data) return <p className="text-muted-foreground">Loading your collections</p>;
    const known = new Set(data.map(({ id }) => id));
    const collections = [...data.map((collection) => changed.find(({ id }) => id === collection.id) ?? collection), ...changed.filter(({ id }) => !known.has(id))];
    return (
        <>
            {collections.length > 0 && (
                <ul className="-mx-2 grid max-h-64 overflow-y-auto">
                    {collections.map((collection) => (
                        <li key={collection.id}>
                            <Item collection={collection} shaderId={shaderId} onChanged={put} />
                        </li>
                    ))}
                </ul>
            )}
            <Form
                submit="Create it with this shader"
                working="Creating it"
                small
                explain={(error) => accountProblem(error, 'save')}
                onSubmit={async (value, form) => {
                    put(await createCollection({ name: value('name').trim(), isPublic: false }, shaderId));
                    form.reset();
                }}
            >
                <Field label="New collection" name="name" maxLength={COLLECTION_NAME_LENGTH} required autoComplete="off" hint="Only you see it, until you make it public in your profile" />
            </Form>
        </>
    );
}

function Item({ collection, shaderId, onChanged }: { collection: Collection; shaderId: string; onChanged: (collection: Collection) => void }) {
    /** What was asked for, until it is saved. */
    const [asked, setAsked] = useState<boolean | null>(null);
    const Icon = collection.isPublic ? Globe : Lock;
    const change = async (inside: boolean) => {
        if (asked !== null) return;
        setAsked(inside);
        try {
            onChanged(await collect(collection, shaderId, inside));
        } catch (error) {
            toast.error(`${collection.name} could not be changed`, { description: accountProblem(error, 'save') });
        }
        setAsked(null);
    };
    return (
        <label className="flex cursor-pointer items-center gap-3 rounded-md px-2 py-2 hover:bg-secondary">
            <input type="checkbox" className="size-4 shrink-0 accent-foreground" checked={asked ?? collection.shaderIds.includes(shaderId)} onChange={(event) => void change(event.target.checked)} />
            <span className="min-w-0 flex-1 truncate">{collection.name}</span>
            <Icon role="img" aria-label={collection.isPublic ? 'Public' : 'Private'} className="size-3.5 shrink-0 text-muted-foreground" />
        </label>
    );
}
