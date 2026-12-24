import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { createBrowserRouter, redirect, RouterProvider } from 'react-router';
import { SiteLayout } from '@/components/site-layout';
import { Toaster } from '@/components/ui/sonner';
import { TooltipProvider } from '@/components/ui/tooltip';
import { HomePage } from '@/pages/home-page';
import { NewPage } from '@/pages/new-page';
import { NoticePage } from '@/pages/notice-page';
import './index.css';

const newShader = { to: '/new', label: 'New shader' };

const router = createBrowserRouter([
    {
        element: <SiteLayout />,
        children: [
            { path: '/', element: <HomePage /> },
            { path: '/new', element: <NewPage /> },
            {
                path: '/explore',
                element: <NoticePage title="Explore is not ready yet" text="This is where you will find shaders from other people. Until then, you can write your own." action={newShader} />
            },
            { path: '/docs', element: <NoticePage title="The docs are not ready yet" text="The first lesson explains the basics while you write a shader." action={{ to: '/learn', label: 'Open the lesson' }} /> },
            // One lesson does not need a list
            { path: '/learn', loader: () => redirect('/learn/normals-to-light') },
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
