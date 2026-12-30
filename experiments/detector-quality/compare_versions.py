"""
Run the cell detection of several versions of ClearMap on the same image and compare the cells they find.

The detection has the steps and the default parameters of the cell map pipeline (background, maxima, shapes, 'source'
intensity). Each version runs from its own git worktree, in its own process, with its own compiled modules (kept in
the work folder, the first run of a version takes several minutes). The image is only read.

From the root of the repository, in the environment of ClearMap:

    python experiments/detector-quality/compare_versions.py /path/to/stitched.npy --out /path/to/results \\
        --crop 1000:1400,1500:1900,300:400 --threshold 500 --size 50 900

--threshold, --background, --maxima, --size and --blocks are those of the sample's config. Use a crop with a few
thousand cells first. The results folder gets the cells of each version, those that differ (csv) and a picture.

ClearMap adapts the blocks to --processes, and the versions without the fixes give other sizes with other blocks. To see
which version is right, run again with a single block, for instance --blocks 100 200 0 for a crop of 100 planes.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPOSITORY = Path(__file__).resolve().parents[2]
VERSIONS = {'before': '71444a5',    # ClearMap before the detection fixes of the fork
            'upstream': '81193ca',  # ClearMap 3.1.5 without them
            'fixed': '33b6e61'}     # The fork, with ClearMap 3.1.5 and the fixes

# Vessel graphs need graph_tool, and the cell detection of the older versions imports it without using it
STAND_IN = '''import importlib.util, sys
from unittest.mock import MagicMock
if importlib.util.find_spec('graph_tool') is None:
    for name in ('', '.topology', '.generation', '.util', '.inference', '.draw', '.spectral', '.stats', '.centrality',
                 '.search', '.flow', '.clustering', '.correlations'):
        sys.modules['graph_tool' + name] = MagicMock(name='graph_tool' + name)
'''


def detect(image, sink, parameters):
    """Runs in the worktree of a version: detect the cells of image, and save their table to sink"""
    import copy
    import pandas as pd
    from ClearMap.ImageProcessing.Experts import Cells

    assert Path(Cells.__file__).resolve().is_relative_to(Path.cwd().resolve()), Cells.__file__
    detection = copy.deepcopy(Cells.default_cell_detection_parameter)
    detection['illumination_correction'] = None
    detection['background_correction']['shape'] = tuple(parameters['background'])
    detection['maxima_detection']['shape'] = parameters['maxima']
    detection['shape_detection']['threshold'] = parameters['threshold']
    detection['intensity_detection']['measure'] = ['source']
    processing = copy.deepcopy(Cells.default_cell_detection_processing_parameter)
    processing.update(processes=parameters['processes'], size_min=parameters['blocks'][0],
                      size_max=parameters['blocks'][1], overlap=parameters['blocks'][2], verbose=False)
    start = time.time()
    cells = Cells.detect_cells(image, cell_detection_parameter=detection, processing_parameter=processing)
    seconds = time.time() - start
    cells = pd.DataFrame(np.asarray(cells) if not isinstance(cells, pd.DataFrame) else cells)
    cells[['x', 'y', 'z', 'size', 'source']].to_csv(sink, index=False)
    print(f'DETECTED {len(cells)} cells in {seconds:.1f} s')


def run_version(name, commit, image, out, work, parameters):
    tree, home = work / f'tree_{commit}', work / f'home_{commit}'
    if not tree.exists():
        subprocess.run(['git', '-C', str(REPOSITORY), 'worktree', 'add', '--detach', str(tree), commit], check=True,
                       capture_output=True)
    if not home.exists():
        home.mkdir(parents=True)
        if (Path.home() / '.clearmap').exists():
            shutil.copytree(Path.home() / '.clearmap', home / '.clearmap')
    tree, home = tree.resolve(), home.resolve()  # The modules are compiled again if the path changes
    (work / 'stand_in').mkdir(exist_ok=True)
    (work / 'stand_in' / 'sitecustomize.py').write_text(STAND_IN)
    # The compiled modules go to the home folder: one per version, or a version could run the code of another
    environment = dict(os.environ, HOME=str(home), PYTHONPATH=os.pathsep.join([str(work / 'stand_in'), str(tree)]),
                       PYTHONUSERBASE=os.environ.get('PYTHONUSERBASE', str(Path.home() / '.local')))
    sink, log = out / f'cells_{name}.csv', out / f'log_{name}.txt'
    sink.unlink(missing_ok=True)
    with open(log, 'w') as log_file:
        subprocess.run([sys.executable, '-W', 'ignore', str(Path(__file__).resolve()), '--detect', str(image),
                        str(sink), json.dumps(parameters)], cwd=tree, env=environment, stdout=log_file,
                       stderr=subprocess.STDOUT)
    done = [line for line in log.read_text().splitlines() if line.startswith('DETECTED')]
    if not done or not sink.exists():
        sys.exit(f'{name} ({commit}) failed, see {log}')
    print(f'{name:>9} ({commit}): {done[-1]}', flush=True)


def match(old, new, distance):
    """Pairs of rows of old and new that are each other's closest cell, within distance (in voxels)"""
    from scipy.spatial import cKDTree
    if not len(old) or not len(new):
        return np.zeros(0, dtype=int), np.zeros(0, dtype=int)
    a, b = old[['x', 'y', 'z']].to_numpy(), new[['x', 'y', 'z']].to_numpy()
    d, to_new = cKDTree(b).query(a)
    _, to_old = cKDTree(a).query(b)
    i = np.flatnonzero((d <= distance) & (to_old[np.minimum(to_new, len(b) - 1)] == np.arange(len(a))))
    return i, to_new[i]


def compare(old_name, new_name, tables, size, distance, out):
    old, new = tables[old_name], tables[new_name]
    i, j = match(old, new, distance)
    a, b = old.iloc[i].reset_index(drop=True), new.iloc[j].reset_index(drop=True)
    shift = np.linalg.norm(a[['x', 'y', 'z']].to_numpy() - b[['x', 'y', 'z']].to_numpy(), axis=1)
    ratio = (b['size'] / a['size'].clip(lower=1)).to_numpy()
    kept = [t['size'].between(*size) for t in (a, b)]
    lost, gained = old.drop(index=old.index[i]), new.drop(index=new.index[j])
    report = {
        'cells': [len(old), len(new)],
        'cells within the size filter': [int(t['size'].between(*size).sum()) for t in (old, new)],
        'same cell in both': len(i),
        f'only in {old_name}': len(lost),
        f'only in {new_name}': len(gained),
        'moved': int((shift > 0).sum()),
        'shift of the moved (median, max), voxels': [round(float(f(shift[shift > 0])), 2) if (shift > 0).any() else 0
                                                     for f in (np.median, np.max)],
        'other size': int((ratio != 1).sum()),
        'size ratio (1st, 50th, 99th percentile)': np.round(np.percentile(ratio, [1, 50, 99]), 2).tolist() if len(i) else [],
        'other intensity': int((a['source'] != b['source']).sum()),
        'pass the size filter only in ' + old_name: int((kept[0] & ~kept[1]).sum()),
        'pass the size filter only in ' + new_name: int((~kept[0] & kept[1]).sum()),
    }
    differ = a.add_suffix('_old').join(b.add_suffix('_new'))[(shift > 0) | (ratio != 1)]
    differ.to_csv(out / f'differ_{old_name}_{new_name}.csv', index=False)
    lost.to_csv(out / f'only_{old_name}_not_{new_name}.csv', index=False)
    gained.to_csv(out / f'only_{new_name}_not_{old_name}.csv', index=False)
    return report


def draw(image, tables, size, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    projection = np.asarray(image).max(axis=2).T
    low, high = np.percentile(projection, [1, 99.7])
    figure, axes = plt.subplots(1, len(tables), figsize=(7 * len(tables), 7 * projection.shape[0] / projection.shape[1] + .5),
                                squeeze=False)
    for axis, (name, cells) in zip(axes[0], tables.items()):
        kept = cells[cells['size'].between(*size)]
        axis.imshow(projection, cmap='gray', vmin=low, vmax=high)
        axis.scatter(kept['x'], kept['y'], s=22, facecolors='none', edgecolors='#ff9f1c', linewidths=.8)
        axis.set_title(f'{name}: {len(kept)} cells within the size filter')
        axis.set_axis_off()
    figure.tight_layout()
    figure.savefig(path, dpi=130)


def main():
    if sys.argv[1:2] == ['--detect']:
        return detect(sys.argv[2], sys.argv[3], json.loads(sys.argv[4]))

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('image', type=Path, help='3D image, x y z (.npy; other formats if ClearMap reads them)')
    parser.add_argument('--out', type=Path, required=True, help='folder for the results')
    parser.add_argument('--work', type=Path, help='folder for the versions, kept between runs (default: OUT/versions)')
    parser.add_argument('--crop', help='x0:x1,y0:y1,z0:z1')
    parser.add_argument('--threshold', type=float, default=500, help='shape_detection threshold')
    parser.add_argument('--background', type=int, nargs=2, default=(10, 10), help='background_correction diameter')
    parser.add_argument('--maxima', type=int, default=5, help='maxima_detection shape')
    parser.add_argument('--size', type=float, nargs=2, default=(50, 900), help='size filter, in voxels')
    parser.add_argument('--blocks', type=int, nargs=3, default=(10, 16, 5), help='size_min size_max overlap')
    parser.add_argument('--processes', type=int, default=2)
    parser.add_argument('--distance', type=float, default=5, help='farthest that a cell can move, in voxels')
    parser.add_argument('--versions', nargs='+', default=list(VERSIONS), help='names of VERSIONS or commits, old first')
    arguments = parser.parse_args()

    import pandas as pd
    out = arguments.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    work = (arguments.work or out / 'versions').resolve()
    work.mkdir(parents=True, exist_ok=True)
    if arguments.image.suffix == '.npy':
        image = np.load(arguments.image, mmap_mode='r')
    else:
        sys.path.insert(0, str(REPOSITORY))
        import ClearMap.IO.IO as clearmap_io
        image = clearmap_io.as_source(str(arguments.image))
    if arguments.crop:
        image = image[tuple(slice(*(int(n) if n else None for n in part.split(':'))) for part in arguments.crop.split(','))]
    image = np.asarray(image)
    if image.ndim != 3:
        sys.exit(f'The image has the shape {image.shape}, 3 dimensions are needed')
    np.save(out / 'image.npy', image)
    print(f'image {image.shape} {image.dtype}, saturated voxels: '
          f'{int((image == np.iinfo(image.dtype).max).sum()) if image.dtype.kind in "ui" else "?"}')

    parameters = dict(threshold=arguments.threshold, background=list(arguments.background), maxima=arguments.maxima,
                      blocks=list(arguments.blocks), processes=arguments.processes)
    print('parameters', parameters, 'size filter', tuple(arguments.size))
    tables = {}
    for name in arguments.versions:
        run_version(name, VERSIONS.get(name, name), out / 'image.npy', out, work, parameters)
        tables[name] = pd.read_csv(out / f'cells_{name}.csv').sort_values(['x', 'y', 'z']).reset_index(drop=True)

    names, reports = list(tables), {}
    pairs = list(zip(names, names[1:])) + ([(names[0], names[-1])] if len(names) > 2 else [])
    for old, new in pairs:
        reports[f'{old} -> {new}'] = report = compare(old, new, tables, arguments.size, arguments.distance, out)
        print(f'\n{old} -> {new}')
        for key, value in report.items():
            print(f'  {key}: {value}')
    (out / 'report.json').write_text(json.dumps(reports, indent=2))
    draw(image, tables, arguments.size, out / 'cells.png')


if __name__ == '__main__':
    main()
