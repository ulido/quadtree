py.install_sources(
  '__init__.py',
  subdir: 'quadtree',
)

py.extension_module(
  '_quadtree',
  ['_quadtree.pyx', 'cQuadTree.c'],
  dependencies: [m_dep],
  cython_args: ['-3'],
  subdir: 'quadtree',
  install: true,
)
