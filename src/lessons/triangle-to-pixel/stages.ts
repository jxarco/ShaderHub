import { BACKGROUND, render, toScreen, toView, type Camera, type Mesh } from '../car/raster';
import { css, paintPixels } from '../car/screen';

/** The car at each point of its way, from numbers to a picture. Each one fills the whole canvas. */
export type Paint = (context: CanvasRenderingContext2D, mesh: Mesh, camera: Camera) => void;

function clear(context: CanvasRenderingContext2D) {
    context.fillStyle = css(BACKGROUND);
    context.fillRect(0, 0, context.canvas.width, context.canvas.height);
}

const points = ({ canvas }: CanvasRenderingContext2D, mesh: Mesh, camera: Camera) => mesh.vertices.map((vertex) => toScreen(toView(vertex, camera), camera.focal, canvas.width, canvas.height));

export const paintVertices: Paint = (context, mesh, camera) => {
    clear(context);
    const size = context.canvas.width / 260;
    context.fillStyle = '#ffffff';
    for (const { x, y } of points(context, mesh, camera)) {
        context.beginPath();
        context.arc(x, y, size, 0, Math.PI * 2);
        context.fill();
    }
};

export const paintTriangles: Paint = (context, mesh, camera) => {
    paintVertices(context, mesh, camera);
    const at = points(context, mesh, camera);
    context.strokeStyle = 'rgb(255 255 255 / 0.4)';
    context.lineWidth = context.canvas.width / 800;
    context.beginPath();
    for (const [a, b, c] of mesh.triangles) {
        context.moveTo(at[a].x, at[a].y);
        context.lineTo(at[b].x, at[b].y);
        context.lineTo(at[c].x, at[c].y);
        context.closePath();
    }
    context.stroke();
};

/** Big pixels, to be able to see them. */
export const COARSE = { width: 64, height: 40 };

export function paintGrid(context: CanvasRenderingContext2D, columns: number, rows: number) {
    const { width, height } = context.canvas;
    context.strokeStyle = 'rgb(255 255 255 / 0.1)';
    context.lineWidth = 1;
    context.beginPath();
    for (let x = 1; x < columns; x++) {
        context.moveTo((x / columns) * width, 0);
        context.lineTo((x / columns) * width, height);
    }
    for (let y = 1; y < rows; y++) {
        context.moveTo(0, (y / rows) * height);
        context.lineTo(width, (y / rows) * height);
    }
    context.stroke();
}

export const paintFragments: Paint = (context, mesh, camera) => {
    const buffers = render(COARSE.width, COARSE.height, mesh, camera);
    buffers.triangle.forEach((triangle, i) => triangle >= 0 && buffers.color.set([150, 153, 165], i * 4));
    paintPixels(context, buffers);
    paintGrid(context, COARSE.width, COARSE.height);
};

export const paintColors: Paint = (context, mesh, camera) => {
    paintPixels(context, render(COARSE.width, COARSE.height, mesh, camera));
    paintGrid(context, COARSE.width, COARSE.height);
};

export const paintPicture: Paint = (context, mesh, camera) => paintPixels(context, render(Math.round(context.canvas.width / 2), Math.round(context.canvas.height / 2), mesh, camera));

/** White is close and black is far. */
export const grayOf = (depth: number, near: number, far: number) => (depth === Infinity ? 0 : 255 * Math.min(1, Math.max(0.08, 1 - (depth - near) / (far - near))));

export const paintDepth: Paint = (context, mesh, camera) => {
    const buffers = render(Math.round(context.canvas.width / 2), Math.round(context.canvas.height / 2), mesh, camera);
    buffers.depth.forEach((depth, i) => {
        const gray = grayOf(depth, camera.distance - 2.2, camera.distance + 2.2);
        buffers.color.set([gray, gray, gray], i * 4);
    });
    paintPixels(context, buffers);
};
