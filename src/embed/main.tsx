import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { TooltipProvider } from '@/components/ui/tooltip';
import '@/hooks/use-theme';
import '@/index.css';
import { readEmbedded } from './address';
import { EmbedPage } from './embed-page';

createRoot(document.getElementById('root')!).render(
    <StrictMode>
        <TooltipProvider>
            <EmbedPage {...readEmbedded(location.search)} />
        </TooltipProvider>
    </StrictMode>
);
