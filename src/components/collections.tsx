import { Globe, Lock, Plus } from 'lucide-react';
import { useState } from 'react';
import { Link, useNavigate } from 'react-router';
import { CollectionDialog } from '@/components/collection-dialog';
import { Message } from '@/components/message';
import { GRID } from '@/components/shader-grid';
import { Button } from '@/components/ui/button';
import { collectionPath, countShaders, createCollection, shadersIn, type Collection, type CollectionDetails } from '@/data/collections';
import type { CommunityShader } from '@/data/community';

/** The collections of someone. Their owner can add more. */
export function Collections({ collections, shaders, own }: { collections: Collection[]; shaders: Map<string, CommunityShader>; own: boolean }) {
    const navigate = useNavigate();
    const [creating, setCreating] = useState<CollectionDetails | null>(null);
    const add = (
        <Button size="lg" variant={collections.length ? 'outline' : 'default'} className="px-3.5" onClick={() => setCreating({ name: '', isPublic: false })}>
            <Plus /> New collection
        </Button>
    );
    return (
        <>
            {own && collections.length > 0 && <div className="mb-5 flex justify-end">{add}</div>}
            {collections.length ? (
                <ul className={GRID}>
                    {collections.map((collection) => (
                        <CollectionCard key={collection.id} collection={collection} shaders={shadersIn(collection, shaders)} own={own} />
                    ))}
                </ul>
            ) : (
                <Message title="No collections yet" text={own ? 'Put shaders together, yours or from others, to find them later or to share them.' : undefined}>
                    {own && add}
                </Message>
            )}
            <CollectionDialog
                title="New collection"
                submit="Create collection"
                details={creating}
                onClose={() => setCreating(null)}
                onSubmit={async (details) => void navigate(collectionPath((await createCollection(details)).id))}
            />
        </>
    );
}

const PICTURES = 4;

function CollectionCard({ collection: { id, name, isPublic }, shaders, own }: { collection: Collection; shaders: CommunityShader[]; own: boolean }) {
    const pictures = shaders.map(({ picture }) => picture).filter((picture) => picture !== null);
    const Icon = isPublic ? Globe : Lock;
    return (
        <li className="relative flex min-w-0 flex-col gap-2.5">
            {/* One alone fills the card, and from there on they share it in four */}
            <div aria-hidden className={`grid aspect-video gap-0.5 overflow-hidden rounded-xl bg-secondary ${pictures.length > 1 ? 'grid-cols-2 grid-rows-2' : ''}`}>
                {pictures.slice(0, PICTURES).map((picture) => (
                    <img key={picture} src={picture} alt="" loading="lazy" className="size-full min-h-0 object-cover" />
                ))}
            </div>
            <div>
                <Link
                    to={collectionPath(id)}
                    className="block truncate font-medium outline-none before:absolute before:inset-0 before:rounded-xl hover:underline hover:underline-offset-4 focus-visible:before:ring-3 focus-visible:before:ring-ring/50"
                >
                    {name}
                </Link>
                <p className="flex items-center gap-1.5 text-sm text-muted-foreground">
                    {own && <Icon role="img" aria-label={isPublic ? 'Public' : 'Private'} className="size-3.5" />}
                    {countShaders(shaders.length)}
                </p>
            </div>
        </li>
    );
}
