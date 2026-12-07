project(
  'quadtree',
  'c',
  'cython',
  version: '0.2.0',
  license: 'MIT',
  meson_version: '>=1.2.0',
  default_options: [
    'c_std=c11',
    'warning_level=1',
  ],
)

py = import('python').find_installation(pure: false)
cc = meson.get_compiler('c')
m_dep = cc.find_library('m', required: false)

subdir('src/quadtree')
