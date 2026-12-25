import { PencilLine } from 'lucide-react';
import { useCallback, useState } from 'react';
import { useParams, useSearchParams } from 'react-router';
import { Collections } from '@/components/collections';
import { LikedShaders } from '@/components/liked-shaders';
import { LocalShaders } from '@/components/local-shaders';
import { LoadFailed, Message } from '@/components/message';
import { OwnShaders } from '@/components/own-shaders';
import { ProfileDialog } from '@/components/profile-dialog';
import { LoadingGrid, ShaderGrid } from '@/components/shader-grid';
import { SortSelect } from '@/components/sort-select';
import { Button } from '@/components/ui/button';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { UserAvatar } from '@/components/user-avatar';
import type { User } from '@/data/account';
import { listCollections, loadShaders, shadersIn, type Collection } from '@/data/collections';
import { listCommunityShaders, listProfiles, type CommunityShader } from '@/data/community';
import { readSort, sortShaders, type Sort } from '@/data/explore';
import { profileTotals, type Profile } from '@/data/profiles';
import { useRequest } from '@/hooks/use-request';
import { useSession } from '@/hooks/use-session';
import { NoticePage } from '@/pages/notice-page';

const load = async () => {
    const [profiles, shaders] = await Promise.all([listProfiles(), listCommunityShaders()]);
    return { profiles, shaders };
};
const EXPLORE = { to: '/explore', label: 'Explore shaders' };

export function ProfilePage() {
    const { handle = '' } = useParams();
    const { data, failed, retry, refresh } = useRequest(load);
    const { status, user } = useSession();

    // Whether a private profile can be seen depends on who is looking
    if (!data || status === 'checking') {
        return (
            <main className={MAIN}>
                <title>{`${handle} - ShaderHub`}</title>
                {failed ? <LoadFailed onRetry={retry} /> : <LoadingProfile />}
            </main>
        );
    }

    const own = user?.profile?.handle === handle ? user.profile : null;
    const profile = own ?? data.profiles.find((profile) => profile.handle === handle);
    // Appwrite does not tell a private profile from one that does not exist
    if (!profile || (!profile.isPublic && !own)) return <NoticePage title="There is no public profile here" text="The address may be wrong, or whoever it belongs to may prefer not to show it." action={EXPLORE} />;

    const shaders = data.shaders.filter(({ author }) => author.id === profile.id);
    return (
        <main className={MAIN}>
            <title>{`${profile.name} - ShaderHub`}</title>
            <Header profile={profile} totals={profileTotals(shaders)} own={own !== null} onChanged={refresh} />
            <Sections key={profile.id} profileId={profile.id} shaders={shaders} owner={own && user} />
        </main>
    );
}

const TABS = { shaders: 'Shaders', collections: 'Collections', liked: 'Liked' } as const;
type Tab = keyof typeof TABS;

/** Everything that someone has here. Only they see what they like, and what is private. */
function Sections({ profileId, shaders, owner }: { profileId: string; shaders: CommunityShader[]; owner: User | null }) {
    const [params, setParams] = useSearchParams();
    const [deleted, setDeleted] = useState(0);
    const own = owner !== null;
    const loadCollections = useCallback(() => listCollections(profileId, own), [profileId, own]);
    const { data: collections, failed, retry, refresh } = useRequest(loadCollections);

    // Visitors only see the tabs when there is something in them
    const tabs: Tab[] = own ? ['shaders', 'collections', 'liked'] : collections?.length ? ['shaders', 'collections'] : ['shaders'];
    const asked = params.get('tab');
    const tab = tabs.find((name) => name === asked) ?? 'shaders';
    const sort = readSort(params);
    const go = (tab: Tab, sort: Sort) => setParams({ ...(tab !== 'shaders' && { tab }), ...(sort !== 'newest' && { sort }) }, { preventScrollReset: true });

    const heading = (count: number) => (
        <div className="mb-5 flex min-h-8 items-center justify-between gap-4">
            <h2 className="text-xl font-semibold tracking-tight">Shaders</h2>
            {count > 1 && <SortSelect value={sort} onChange={(sort) => go('shaders', sort)} />}
        </div>
    );
    const content = {
        shaders: owner ? (
            <>
                {/* Deleting a shader also deletes its unsaved changes, so they are read again */}
                <LocalShaders key={deleted} title="Not saved yet" className="mb-12" />
                <OwnShaders user={owner} sort={sort} onDeleted={() => setDeleted(deleted + 1)}>
                    {heading}
                </OwnShaders>
            </>
        ) : (
            <>
                {heading(shaders.length)}
                {shaders.length ? <ShaderGrid shaders={sortShaders(shaders, sort)} /> : <Message title="No public shaders yet" />}
            </>
        ),
        collections: failed ? <LoadFailed onRetry={retry} /> : collections ? <LoadedCollections collections={collections} owner={owner} /> : <LoadingGrid />,
        liked: owner && <LikedShaders userId={owner.id} />
    };
    if (tabs.length === 1) return <section>{content.shaders}</section>;
    return (
        <Tabs
            value={tab}
            onValueChange={(value) => {
                // Some could have changed from the menus of the shaders
                if (value === 'collections') refresh();
                go(value as Tab, sort);
            }}
            className="gap-6"
        >
            <TabsList aria-label="Sections of this page">
                {tabs.map((name) => (
                    <TabsTrigger key={name} value={name} className="px-3">
                        {TABS[name]}
                    </TabsTrigger>
                ))}
            </TabsList>
            {tabs.map((name) => (
                <TabsContent key={name} value={name}>
                    {content[name]}
                </TabsContent>
            ))}
        </Tabs>
    );
}

function LoadedCollections({ collections, owner }: { collections: Collection[]; owner: User | null }) {
    // The user is another object after each change of the account
    const { data: shaders, failed, retry } = useRequest(useCallback(() => loadShaders(owner), [owner?.id]));
    if (failed) return <LoadFailed onRetry={retry} />;
    if (!shaders) return <LoadingGrid />;
    // An empty one only matters to whoever is filling it
    return <Collections collections={owner ? collections : collections.filter((collection) => shadersIn(collection, shaders).length)} shaders={shaders} own={owner !== null} />;
}

const MAIN = 'mx-auto w-full max-w-7xl px-4 pt-10 pb-16 lg:px-10';

function Header({ profile, totals, own, onChanged }: { profile: Profile; totals: ReturnType<typeof profileTotals>; own: boolean; onChanged: () => void }) {
    const { handle, name, bio, avatar, isPublic } = profile;
    const [editing, setEditing] = useState(false);
    return (
        <header className="mb-11 flex flex-wrap items-center gap-x-6 gap-y-5">
            <UserAvatar name={name} picture={avatar} className="size-20 sm:size-24" textClassName="text-2xl font-semibold text-foreground" />
            <div className="min-w-0 flex-[1_1_260px]">
                <h1 className="text-[32px] leading-tight font-semibold tracking-tight break-words">{name}</h1>
                {name !== handle && <p className="text-muted-foreground">@{handle}</p>}
                {!isPublic && <p className="mt-1 text-sm text-muted-foreground">Private: only you can see this page</p>}
                {bio && <p className="mt-2 max-w-prose break-words whitespace-pre-line">{bio}</p>}
                {own && (
                    <>
                        <Button variant="outline" size="sm" className="mt-3" onClick={() => setEditing(true)}>
                            <PencilLine /> Edit profile
                        </Button>
                        <ProfileDialog profile={profile} open={editing} onOpenChange={setEditing} onSaved={onChanged} />
                    </>
                )}
            </div>
            <dl className="flex gap-7">
                {Object.entries(totals).map(([label, total]) => (
                    <div key={label} className="flex flex-col-reverse">
                        <dt className="text-sm text-muted-foreground first-letter:uppercase">{own && label === 'shaders' ? 'public shaders' : label}</dt>
                        <dd className="text-xl font-semibold tabular-nums">{total.toLocaleString('en')}</dd>
                    </div>
                ))}
            </dl>
        </header>
    );
}

function LoadingProfile() {
    return (
        <>
            <div aria-hidden className="mb-11 flex items-center gap-6 motion-safe:animate-pulse">
                <div className="size-20 rounded-full bg-secondary sm:size-24" />
                <div className="h-8 w-48 rounded-md bg-secondary" />
            </div>
            <LoadingGrid />
        </>
    );
}
