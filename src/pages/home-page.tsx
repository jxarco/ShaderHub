import type { ReactNode } from 'react';
import { Link } from 'react-router';
import candyTorus from '@/assets/home/candy-torus.jpg';
import fiveRidges from '@/assets/home/five-ridges.jpg';
import hero from '@/assets/home/hero.avif';
import julia from '@/assets/home/julia.jpg';
import warpedInk from '@/assets/home/warped-ink.jpg';
import { LessonRow } from '@/components/lesson-row';
import { LocalShaders } from '@/components/local-shaders';
import { Button } from '@/components/ui/button';
import { createProject, type TemplateId } from '@/format/templates';
import { preferredLanguage } from '@/hooks/use-language';
import { useOpenProject } from '@/hooks/use-open-project';
import { LESSONS, lessonPath } from '@/lessons';

const [FIRST_LESSON] = LESSONS;

/** The ones without a template are pictures until their shader exists. */
const FEATURED: { name: string; image: string; template?: TemplateId }[] = [
    { name: 'Candy torus', image: candyTorus, template: 'post' },
    { name: 'Warped ink', image: warpedInk },
    { name: 'Julia, slowly', image: julia },
    { name: 'Five ridges', image: fiveRidges }
];

const WIDTH = 'mx-auto w-full max-w-7xl px-4 lg:px-10';

export function HomePage() {
    return (
        <main>
            <title>ShaderHub</title>
            <section className={`${WIDTH} flex flex-wrap items-center gap-x-16 gap-y-10 pt-10 pb-12`}>
                <div className="flex-[1_1_320px]">
                    <h1 className="mb-4.5 text-[clamp(38px,4.4vw,60px)] leading-[1.04] font-semibold tracking-[-0.035em] text-balance">See what your shader is doing</h1>
                    <p className="mb-7 max-w-[430px] text-lg leading-[1.55]">Write WGSL or GLSL, run it on a 3D model or the whole screen, and click any variable to see it.</p>
                    <div className="flex flex-wrap gap-3">
                        <Button asChild size="lg" className="px-3.5">
                            <Link to="/new">New shader</Link>
                        </Button>
                        <Button asChild size="lg" variant="outline" className="px-3.5">
                            <Link to={lessonPath(FIRST_LESSON)}>Start the first lesson</Link>
                        </Button>
                    </div>
                </div>
                <figure className="min-w-0 flex-[1.4_1_min(440px,100%)]">
                    <img src={hero} width={1420} height={1100} alt="One torus cut in four bands, each showing a different variable of the same shader" className="h-auto w-full" />
                    {/* As wide as the lower end of each band */}
                    <figcaption className="mt-3 grid grid-cols-[16fr_24fr_25fr_35fr] text-center font-mono text-xs text-muted-foreground sm:text-sm">
                        <span>normal</span>
                        <span>uv</span>
                        <span>diffuse</span>
                        <span>color</span>
                    </figcaption>
                </figure>
            </section>
            <LocalShaders className={`${WIDTH} pb-14`} />
            <section className={`${WIDTH} pb-14`}>
                <div className="mb-5 flex items-baseline justify-between gap-4">
                    <h2 className="text-xl font-semibold tracking-tight">Featured</h2>
                    <Link to="/explore" className="text-sm text-muted-foreground underline underline-offset-4 hover:text-foreground">
                        Explore all shaders
                    </Link>
                </div>
                <ul className="grid grid-cols-[repeat(auto-fill,minmax(min(260px,100%),1fr))] gap-x-6 gap-y-8">
                    {FEATURED.map((shader) => (
                        <FeaturedCard key={shader.name} {...shader} />
                    ))}
                </ul>
            </section>
            <section className="border-t bg-card">
                <div className={`${WIDTH} py-12`}>
                    <LessonRow lesson={FIRST_LESSON} lead="The first lesson.">
                        <div className="flex flex-wrap items-center gap-x-5 gap-y-3">
                            <Button asChild size="lg" variant="outline" className="px-3.5">
                                <Link to={lessonPath(FIRST_LESSON)}>Open the lesson</Link>
                            </Button>
                            <Link to="/learn" className="text-sm text-muted-foreground underline underline-offset-4 hover:text-foreground">
                                See all lessons
                            </Link>
                        </div>
                    </LessonRow>
                </div>
            </section>
        </main>
    );
}

function FeaturedCard({ name, image, template }: { name: string; image: string; template?: TemplateId }) {
    const open = useOpenProject();
    const card = (tag: ReactNode) => (
        <>
            <img src={image} alt="" loading="lazy" className="aspect-video w-full rounded-xl object-cover" />
            <span className="flex items-center gap-2">
                <span className="min-w-0 flex-1 truncate font-medium">{name}</span>
                {tag}
            </span>
        </>
    );
    return (
        <li>
            {template ? (
                <button
                    type="button"
                    onClick={() => open(createProject(template, preferredLanguage(), name), { reuse: true })}
                    className="flex w-full flex-col gap-2.5 rounded-xl text-left outline-none hover:underline hover:underline-offset-4 focus-visible:ring-3 focus-visible:ring-ring/50"
                >
                    {card(<span className="rounded-md border px-1.5 py-0.5 font-mono text-xs text-muted-foreground">Mesh</span>)}
                </button>
            ) : (
                <div className="flex flex-col gap-2.5">{card(<span className="text-sm text-muted-foreground">Coming soon</span>)}</div>
            )}
        </li>
    );
}
