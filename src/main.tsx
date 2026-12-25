import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { createBrowserRouter, redirect, RouterProvider } from 'react-router';
import { SiteLayout } from '@/components/site-layout';
import { Toaster } from '@/components/ui/sonner';
import { TooltipProvider } from '@/components/ui/tooltip';
import { ExplorePage } from '@/pages/explore-page';
import { HomePage } from '@/pages/home-page';
import { LearnPage } from '@/pages/learn-page';
import { NewPage } from '@/pages/new-page';
import { NoticePage } from '@/pages/notice-page';
import { ProfilePage } from '@/pages/profile-page';
import { createId } from '@/format/project';
import { decodeV1Id } from '@/format/v1';
import './index.css';

// The router gives the first page of every visit the same key, and would open it where another one was left
if (!history.state?.key) history.replaceState({ ...history.state, key: createId() }, '');

const router = createBrowserRouter([
    {
        element: <SiteLayout />,
        children: [
            { path: '/', element: <HomePage /> },
            { path: '/new', element: <NewPage /> },
            { path: '/explore', element: <ExplorePage /> },
            // The first version used the same address
            { path: '/user/:handle', element: <ProfilePage /> },
            {
                path: '/collection/:id',
                lazy: async () => ({ Component: (await import('@/pages/collection-page')).CollectionPage })
            },
            // Links from the first version
            { path: '/view/:id', loader: ({ params }) => redirect(`/shader/${decodeV1Id(params.id!) ?? params.id}`) },
            {
                path: '/docs',
                lazy: async () => ({ Component: (await import('@/pages/docs-page')).DocsPage })
            },
            {
                path: '/docs/changelog',
                lazy: async () => ({ Component: (await import('@/pages/changelog-page')).ChangelogPage })
            },
            { path: '/learn', element: <LearnPage /> },
            {
                path: '/learn/:slug',
                lazy: async () => ({ Component: (await import('@/pages/lesson-page')).LessonPage })
            },
            {
                path: '/snippets',
                lazy: async () => ({ Component: (await import('@/pages/snippets-page')).SnippetsPage })
            },
            {
                path: '/account',
                lazy: async () => ({ Component: (await import('@/pages/account-page')).AccountPage })
            },
            // The links of the emails, in src/data/account.ts
            {
                path: '/verify-email',
                lazy: async () => ({ Component: (await import('@/pages/verify-email-page')).VerifyEmailPage })
            },
            {
                path: '/reset-password',
                lazy: async () => ({ Component: (await import('@/pages/reset-password-page')).ResetPasswordPage })
            },
            { path: '*', element: <NoticePage title="Page not found" text="The address may be wrong, or the page may have moved." action={{ to: '/', label: 'Go to the home page' }} /> }
        ]
    },
    {
        path: '/shader/:id',
        lazy: async () => ({ Component: (await import('@/pages/editor-page')).EditorPage })
    }
]);

const start = () =>
    createRoot(document.getElementById('root')!).render(
        <StrictMode>
            <TooltipProvider>
                <RouterProvider router={router} />
                <Toaster position="bottom-center" />
            </TooltipProvider>
        </StrictMode>
    );

// Pages that load their code apart have to be there from the first render: the scroll goes to its place only once
if (router.state.initialized) start();
else {
    const stop = router.subscribe(({ initialized }) => {
        if (!initialized) return;
        stop();
        start();
    });
}
