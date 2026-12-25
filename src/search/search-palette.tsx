import { ArrowRight, BookOpen, CircleUser, Code, Compass, FileText, History, Library, Monitor, Moon, Plus, Settings2, Sun, type LucideIcon } from 'lucide-react';
import { useCallback, useMemo, useRef, useState } from 'react';
import { useNavigate } from 'react-router';
import { Button } from '@/components/ui/button';
import { Command, CommandGroup, CommandInput, CommandItem, CommandList } from '@/components/ui/command';
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog';
import { UserAvatar } from '@/components/user-avatar';
import type { User } from '@/data/account';
import { listCommunityShaders, listProfiles } from '@/data/community';
import { listProjects, loadThumbnail } from '@/data/local-projects';
import { listOwnShaders } from '@/data/own-shaders';
import { profilePath } from '@/data/profiles';
import { useRequest } from '@/hooks/use-request';
import { useSession } from '@/hooks/use-session';
import { useTheme, type Theme } from '@/hooks/use-theme';
import { docsEntries, GROUPS, lessonEntries, ownEntries, peopleEntries, searchAll, shaderEntries, snippetEntries, type Entry, type Group } from './entries';

export interface PaletteProps {
    open: boolean;
    onOpenChange: (open: boolean) => void;
}

/** Finds anything in the site, and goes there. */
export function SearchPalette({ open, onOpenChange }: PaletteProps) {
    /** Where the keyboard was, which with the shortcut can be anywhere, such as in the code. */
    const before = useRef<Element | null>(null);
    return (
        <Dialog open={open} onOpenChange={onOpenChange}>
            <DialogContent
                showCloseButton={false}
                onOpenAutoFocus={() => (before.current = document.activeElement)}
                onCloseAutoFocus={() => before.current instanceof HTMLElement && before.current.focus({ preventScroll: true })}
                className="top-[8dvh] translate-y-0 gap-0 overflow-hidden p-0 sm:top-[16dvh] sm:max-w-xl"
            >
                <DialogHeader className="sr-only">
                    <DialogTitle>Search</DialogTitle>
                    <DialogDescription>Shaders, lessons, docs, snippets and people. The arrows move through the results, and Enter opens one.</DialogDescription>
                </DialogHeader>
                <Palette onClose={() => onOpenChange(false)} />
            </DialogContent>
        </Dialog>
    );
}

const LESSONS = lessonEntries();
const DOCS = docsEntries();
const SNIPPETS = snippetEntries();

const ICONS: Record<Group, LucideIcon> = { own: Code, shaders: Code, lessons: BookOpen, docs: FileText, snippets: Library, people: CircleUser, pages: ArrowRight };

const PLACES: Entry[] = [
    { id: 'new', title: 'New shader', keywords: 'create template import unity', to: '/new', Icon: Plus },
    { id: 'explore', title: 'Explore', keywords: 'shaders community', to: '/explore', Icon: Compass },
    { id: 'learn', title: 'Learn', keywords: 'lessons course', to: '/learn', Icon: BookOpen },
    { id: 'snippets', title: 'Snippets', keywords: 'functions library', to: '/snippets', Icon: Library },
    { id: 'docs', title: 'Docs', keywords: 'guide help documentation', to: '/docs', Icon: FileText }
];

const THEMES: [theme: Theme, title: string, Icon: LucideIcon][] = [
    ['light', 'Light theme', Sun],
    ['dark', 'Dark theme', Moon],
    ['system', 'Theme of the system', Monitor]
];

function pageEntries(user: User | null, setTheme: (theme: Theme) => void): Entry[] {
    return [
        ...PLACES,
        { id: 'changelog', title: 'Changelog', keywords: 'versions releases news', to: '/docs/changelog', Icon: History },
        ...(user?.profile ? [{ id: 'profile', title: 'Your profile', keywords: 'collections liked', to: profilePath(user.profile.handle), Icon: CircleUser }] : []),
        ...(user ? [{ id: 'account', title: 'Your account', keywords: 'password email', to: '/account', Icon: Settings2 }] : []),
        ...THEMES.map(([theme, title, Icon]) => ({ id: theme, title, keywords: 'appearance mode', to: () => setTheme(theme), Icon }))
    ];
}

const RECENT = 5;

function Palette({ onClose }: { onClose: () => void }) {
    const navigate = useNavigate();
    const { user } = useSession();
    const { setTheme } = useTheme();
    const [query, setQuery] = useState('');
    const input = useRef<HTMLInputElement>(null);
    const shaders = useRequest(listCommunityShaders);
    const profiles = useRequest(listProfiles);
    // The user is another object after each change of the account
    const mine = useRequest(useCallback(async () => (user ? listOwnShaders(user) : []), [user?.id]));
    const [projects] = useState(listProjects);

    const own = useMemo(() => ownEntries(projects, mine.data ?? [], loadThumbnail), [projects, mine.data]);
    const pages = useMemo(() => pageEntries(user, setTheme), [user, setTheme]);
    const search = useMemo(
        () => searchAll({ own, shaders: shaders.data ? shaderEntries(shaders.data, own) : [], lessons: LESSONS, docs: DOCS, snippets: SNIPPETS, people: profiles.data ? peopleEntries(profiles.data) : [], pages }),
        [own, shaders.data, profiles.data, pages]
    );
    const results = useMemo(() => search(query), [search, query]);
    const empty = !query.trim();
    const total = results.reduce((sum, { found }) => sum + found.length, 0);

    const requests = [shaders, profiles, mine];
    const failed = requests.filter((request) => request.failed);
    const loading = requests.some((request) => !request.data && !request.failed);

    /** Whether what is chosen goes to another tab, as with any link. */
    const apart = useRef(false);
    const go = ({ to }: Pick<Entry, 'to'>) => {
        if (typeof to !== 'string') to();
        else if (apart.current) return void window.open(to, '_blank');
        // Opening again the shader that is already open would lose the history of its changes
        else if (!to.startsWith('/shader/') || to !== location.pathname) void navigate(to);
        onClose();
    };

    const item = (group: Group, entry: Entry) => <Result key={entry.id} group={group} entry={entry} onSelect={() => go(entry)} />;
    return (
        <Command
            shouldFilter={false}
            // Ctrl K would be going up
            vimBindings={false}
            label="Search"
            onKeyDownCapture={(event) => (apart.current = event.metaKey || event.ctrlKey)}
            onClickCapture={(event) => (apart.current = event.metaKey || event.ctrlKey)}
            className="p-0 [&_[data-slot=input-group]]:h-11! [&_[data-slot=input-group]]:border-0! [&_[data-slot=input-group]]:bg-transparent! [&_[data-slot=input-group]]:ring-0!"
        >
            <CommandInput ref={input} value={query} onValueChange={setQuery} placeholder="Search shaders, lessons, docs, people…" className="text-base sm:text-sm" />
            <CommandList label="Results" className="max-h-[min(60dvh,440px)] scroll-py-2 border-t p-1">
                {empty && own.length > 0 && <CommandGroup heading="Your latest shaders">{own.slice(0, RECENT).map((entry) => item('own', entry))}</CommandGroup>}
                {empty && <CommandGroup heading={GROUPS.pages}>{PLACES.map((entry) => item('pages', entry))}</CommandGroup>}
                {results.map(({ group, found, total }) => (
                    <CommandGroup key={group} heading={GROUPS[group]}>
                        {found.map((entry) => item(group, entry))}
                        {group === 'shaders' && total > found.length && (
                            <CommandItem value="all shaders" onSelect={() => go({ to: `/explore?${new URLSearchParams({ q: query.trim() })}` })} className="gap-3 text-muted-foreground dark:data-selected:bg-foreground/10 [&>.lucide-check]:hidden">
                                <span className="grid w-12 place-items-center">
                                    <Compass />
                                </span>
                                See all of them in Explore
                            </CommandItem>
                        )}
                    </CommandGroup>
                ))}
                {!empty && !total && !loading && (
                    <p className="px-4 py-8 text-center text-sm text-muted-foreground">
                        Nothing found for “<span className="break-words">{query.trim()}</span>”. Try fewer words.
                    </p>
                )}
                {loading && !empty && <p className="px-3 py-2 text-sm text-muted-foreground">Looking for more in the community…</p>}
            </CommandList>
            {failed.length > 0 && (
                <div role="alert" className="flex items-center justify-between gap-3 border-t py-1.5 pr-1.5 pl-3 text-sm text-muted-foreground">
                    Shaders and people could not be loaded.
                    <Button
                        variant="ghost"
                        size="sm"
                        onClick={() => {
                            failed.forEach(({ retry }) => retry());
                            // This button is about to go
                            input.current?.focus();
                        }}
                    >
                        Try again
                    </Button>
                </div>
            )}
            <p role="status" className="sr-only">
                {!empty && !loading && (total === 1 ? '1 result' : `${total} results`)}
            </p>
        </Command>
    );
}

function Result({ group, entry, onSelect }: { group: Group; entry: Entry; onSelect: () => void }) {
    const { id, title, detail, badge, picture, avatar } = entry;
    const Icon = entry.Icon ?? ICONS[group];
    return (
        <CommandItem value={`${group} ${id}`} onSelect={onSelect} className="gap-3 dark:data-selected:bg-foreground/10 [&>.lucide-check]:hidden">
            <span aria-hidden className="grid w-12 shrink-0 place-items-center text-muted-foreground">
                {picture ? <img src={picture} alt="" loading="lazy" className="aspect-video w-full rounded-sm bg-secondary object-cover" /> : avatar !== undefined ? <UserAvatar name={title} picture={avatar} className="size-7" textClassName="text-xs" /> : <Icon />}
            </span>
            <span className="min-w-0 flex-1">
                <span className="block truncate">{title}</span>
                {detail && <span className="block truncate text-xs text-muted-foreground">{detail}</span>}
            </span>
            {badge && <span className="shrink-0 rounded-md border px-1.5 py-0.5 font-mono text-[11px] text-muted-foreground">{badge}</span>}
        </CommandItem>
    );
}
