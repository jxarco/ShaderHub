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
import { decodeV1Id } from '@/format/v1';
import './index.css';

const router = createBrowserRouter([
    {
        element: <SiteLayout />,
        children: [
            { path: '/', element: <HomePage /> },
            { path: '/new', element: <NewPage /> },
            { path: '/explore', element: <ExplorePage /> },
            // The first version used the same address
            { path: '/user/:handle', element: <ProfilePage /> },
            // Links from the first version
            { path: '/view/:id', loader: ({ params }) => redirect(`/shader/${decodeV1Id(params.id!) ?? params.id}`) },
            { path: '/docs', element: <NoticePage title="The docs are not ready yet" text="The lessons explain the basics while you write a shader." action={{ to: '/learn', label: 'See the lessons' }} /> },
            { path: '/learn', element: <LearnPage /> },
            {
                path: '/learn/:slug',
                lazy: async () => ({ Component: (await import('@/pages/lesson-page')).LessonPage }),
                HydrateFallback: () => null
            },
            { path: '*', element: <NoticePage title="Page not found" text="The address may be wrong, or the page may have moved." action={{ to: '/', label: 'Go to the home page' }} /> }
        ]
    },
    {
        path: '/shader/:id',
        lazy: async () => ({ Component: (await import('@/pages/editor-page')).EditorPage }),
        HydrateFallback: () => null
    }
]);

createRoot(document.getElementById('root')!).render(
    <StrictMode>
        <TooltipProvider>
            <RouterProvider router={router} />
            <Toaster position="bottom-center" />
        </TooltipProvider>
    </StrictMode>
);
