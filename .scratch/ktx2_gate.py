import py_compile
py_compile.compile('tools/omniworld/cereworld_three_pbr_renderer.py', doraise=True)
txt = open('tools/omniworld/cereworld_three_pbr_renderer.py').read()
assert 'import { KTX2Loader }' not in txt
assert "import('three/addons/loaders/KTX2Loader.js')" in txt
print('OK')