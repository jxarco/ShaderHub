import { Ellipsis, Globe, ListPlus, Lock, PencilLine, Trash2 } from 'lucide-react';
import { useCallback, useEffect, useState, type ReactNode } from 'react';
import { Link } from 'react-router';
import { toast } from 'sonner';
import { CollectDialog } from '@/components/collect-dialog';
import { CommunityCard } from '@/components/community-card';
import { DeleteShaderDialog } from '@/components/delete-shader-dialog';
import { DetailsDialog } from '@/components/details-dialog';
import { LoadFailed, Message } from '@/components/message';
import { GRID, LoadingGrid } from '@/components/shader-grid';
import { Button } from '@/components/ui/button';
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuSeparator, DropdownMenuTrigger } from '@/components/ui/dropdown-menu';
import { accountProblem, type User } from '@/data/account';
import type { CommunityShader } from '@/data/community';
import { sortShaders, type Sort } from '@/data/explore';
import type { Details } from '@/data/details';
import { detailsOf, listOwnShaders, openOwnShader, readPicture, updateDetails } from '@/data/own-shaders';
import { useRequest } from '@/hooks/use-request';

/** All the shaders of whoever is signed in, also the private ones, and what can be done with them. */
export function OwnShaders({ user, sort, onDeleted, children }: { user: User; sort: Sort; onDeleted: () => void; children: (count: number) => ReactNode }) {
    // The user is another object after each change of the account
    const load = useCallback(() => listOwnShaders(user), [user.id]);
    const { data, failed, retry } = useRequest(load);
    /** The ones that changed after loading. Null is deleted. */
    const [changes, setChanges] = useState<Record<string, CommunityShader | null>>({});
    const [editing, setEditing] = useState<CommunityShader | null>(null);
    const [deleting, setDeleting] = useState<CommunityShader | null>(null);
    const [collecting, setCollecting] = useState<CommunityShader | null>(null);
    const change = (id: string, shader: CommunityShader | null) => setChanges((before) => ({ ...before, [id]: shader }));

    const save = async (shader: CommunityShader, details: Details) => change(shader.id, await updateDetails(user, shader, details));
    const switchVisibility = async (shader: CommunityShader) => {
        const isPublic = !shader.isPublic;
        try {
            await save(shader, { ...detailsOf(shader), isPublic });
            toast(isPublic ? `Anyone can see ${shader.name} now` : `Only you can see ${shader.name} now`);
        } catch (error) {
            toast.error('It could not be changed', { description: accountProblem(error, 'save') });
        }
    };

    const shaders = data?.map((shader) => (shader.id in changes ? changes[shader.id] : shader)).filter((shader) => shader !== null);
    return (
        <>
            {children(shaders?.length ?? 0)}
            {failed ? (
                <LoadFailed onRetry={retry} />
            ) : !shaders ? (
                <LoadingGrid />
            ) : !shaders.length ? (
                <Message title="You have not saved any shader yet">
                    <Button asChild size="lg" className="px-3.5">
                        <Link to="/new">New shader</Link>
                    </Button>
                </Message>
            ) : (
                <ul className={GRID}>
                    {sortShaders(shaders, sort).map((shader) => (
                        <OwnCard key={shader.id} user={user} shader={shader}>
                            <DropdownMenu>
                                <DropdownMenuTrigger asChild>
                                    <Button variant="ghost" size="icon" className="relative" aria-label={`More about ${shader.name}`}>
                                        <Ellipsis />
                                    </Button>
                                </DropdownMenuTrigger>
                                <DropdownMenuContent align="end" className="w-52">
                                    <DropdownMenuItem onSelect={() => setEditing(shader)}>
                                        <PencilLine /> Edit details
                                    </DropdownMenuItem>
                                    <DropdownMenuItem onSelect={() => void switchVisibility(shader)}>
                                        {shader.isPublic ? <Lock /> : <Globe />} {shader.isPublic ? 'Make it private' : 'Make it public'}
                                    </DropdownMenuItem>
                                    <DropdownMenuItem onSelect={() => setCollecting(shader)}>
                                        <ListPlus /> Add to a collection
                                    </DropdownMenuItem>
                                    <DropdownMenuSeparator />
                                    <DropdownMenuItem variant="destructive" onSelect={() => setDeleting(shader)}>
                                        <Trash2 /> Delete
                                    </DropdownMenuItem>
                                </DropdownMenuContent>
                            </DropdownMenu>
                        </OwnCard>
                    ))}
                </ul>
            )}
            <DetailsDialog
                title="Edit details"
                text="They change right away."
                submit="Save details"
                working="Saving them"
                details={editing && detailsOf(editing)}
                onClose={() => setEditing(null)}
                onSubmit={(details) => save(editing!, details)}
            />
            <CollectDialog user={user} shader={collecting} onClose={() => setCollecting(null)} />
            <DeleteShaderDialog
                shader={deleting}
                onDeleted={({ id }) => {
                    change(id, null);
                    onDeleted();
                }}
                onClose={() => setDeleting(null)}
            />
        </>
    );
}

/** One that can be private, which only its author can read. */
export function OwnCard({ user, shader, children }: { user: User; shader: CommunityShader; children: ReactNode }) {
    const picture = usePrivatePicture(shader.isPublic ? null : shader.pictureId);
    return (
        <CommunityCard
            shader={{ ...shader, picture: shader.isPublic ? shader.picture : picture }}
            load={async () => (await openOwnShader(user, shader.id))?.project ?? null}
            caption={
                <span className="flex items-center gap-1.5">
                    {shader.isPublic ? <Globe aria-hidden className="size-3.5" /> : <Lock aria-hidden className="size-3.5" />}
                    {shader.isPublic ? 'Public' : 'Private'}
                </span>
            }
        >
            {children}
        </CommunityCard>
    );
}

/** An image cannot ask for something private by itself, because the browser does not send the session with it. */
function usePrivatePicture(id: string | null): string | null {
    const [picture, setPicture] = useState<{ id: string; url: string } | null>(null);
    useEffect(() => {
        if (!id) return;
        let url: string | null = null;
        let stale = false;
        readPicture(id).then(
            (read) => {
                url = read;
                if (stale) URL.revokeObjectURL(read);
                else setPicture({ id, url: read });
            },
            () => {}
        );
        return () => {
            stale = true;
            if (url) URL.revokeObjectURL(url);
        };
    }, [id]);
    return picture?.id === id ? picture.url : null;
}
