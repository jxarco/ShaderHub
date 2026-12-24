import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { createBrowserRouter, RouterProvider } from 'react-router';
import { Toaster } from '@/components/ui/sonner';
import { TooltipProvider } from '@/components/ui/tooltip';
import { StartPage } from '@/pages/start-page';
import './index.css';

const router = createBrowserRouter([
    { path: '/', element: <StartPage /> },
    {
        path: '/shader/:id',
        lazy: async () => ({ Component: (await import('@/pages/editor-page')).EditorPage }),
        HydrateFallback: () => null
    },
    { path: '*', element: <StartPage /> }
]);

createRoot(document.getElementById('root')!).render(
    <StrictMode>
        <TooltipProvider>
            <RouterProvider router={router} />
            <Toaster position="bottom-center" />
        </TooltipProvider>
    </StrictMode>
);
