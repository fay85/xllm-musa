#!/usr/bin/env python3
"""Generate a dependency-only reuse graph in out/. Never run the donor build."""
from pathlib import Path
import subprocess
import hashlib
import re

root = Path.cwd()
src, cache, out = (root / x for x in ('src', 'build', 'out'))
# Replay only this reviewed CMake graph, with a fresh service output tree.
expected = '4f0c68021fd65e8bfcc97c8ee202079f6c2cd6bccd3413b6799ea8d943299736'
if hashlib.sha256((cache / 'build.ninja').read_bytes()).hexdigest() != expected:
    raise SystemExit('Expected the pinned issue3 build cache. See README.md.')
cmake = (cache / 'CMakeCache.txt').read_text()
old_build = re.search(r'^CMAKE_CACHEFILE_DIR:INTERNAL=(.+)$', cmake, re.M)[1]
old_src = re.search(r'^CMAKE_HOME_DIRECTORY:INTERNAL=(.+)$', cmake, re.M)[1]
assert (src / 'xllm_service').is_dir() and not out.is_symlink()
lines = subprocess.check_output(
    ['ninja', '-t', 'commands', 'xllm_master_serving'],
    cwd=cache, text=True).splitlines()
cmd_digest = hashlib.sha256(('\n'.join(lines) + '\n').encode()).hexdigest()
if cmd_digest != 'aa640fd41ecd3f6990b65460e2d6e132078e045647ae6071c2b4f67fb3d038be':
    raise SystemExit('Command graph mismatch. See README.md.')
out.mkdir(exist_ok=True)
rules = ['''rule execute
  command = $cmd
  description = RUN $out
rule compiler
  command = $cmd
  depfile = $out.d
  deps = gcc
  description = CXX $out
''']
def add(output, deps, cmd, kind='execute'):
    target = Path(output.split()[0])
    assert not target.is_absolute() and '..' not in target.parts
    (out / target).parent.mkdir(parents=True, exist_ok=True)
    rules.append('build ' + output + ': ' + kind + ' ' + deps +
                 '\n  cmd = ' + cmd.replace('$', '$$'))

protos, objects, libs = [], [], []
exe = 'xllm_service/xllm_master_serving'
for line in lines:
    cmd = (line.replace(old_build + '/third_party', str(cache / 'third_party'))
           .replace(old_build, str(out)).replace(old_src, str(src))
           .replace('torch/include /usr/local/lib/',
                    'torch/include -idirafter /usr/local/lib/'))
    if line.startswith('cd ' + old_build + '/xllm_service/proto ') and ' --cpp_out ' in line:
        inp = Path(cmd.split()[-1])
        stem = 'xllm_service/proto/' + inp.stem + '.pb.'
        protos.append(stem + 'h')
        add(stem + 'h ' + stem + 'cc', str(inp), cmd)
    elif line.startswith('/usr/bin/g++ ') and ' -o xllm_service/' in line:
        obj = cmd.split(' -o ')[1].split()[0]
        inp = cmd.split(' -c ')[1].removeprefix(str(out) + '/')
        objects.append(obj)
        add(obj, inp + ' || generated', cmd, 'compiler')
        if obj.endswith('/qwen3_coder_detector.cpp.o'):
            test_cxx = cmd.split(' -MD ')[0]
    elif 'rm -f xllm_service/' in line:
        lib, objs = cmd.split('ar qc ')[1].split(' &&')[0].split(maxsplit=1)
        libs.append(lib)
        add(lib, objs, cmd)
    elif ' -o ' + exe + ' ' in line:
        link = cmd.replace(' third_party/', ' ' + str(cache / 'third_party') + '/')
assert len(protos) >= 27 and len(objects) >= 158 and len(libs) >= 82
rules.append('build generated: phony ' + ' '.join(protos))
add(exe, ' '.join(objects + libs), link)
test_inputs = [
    src / 'tests/xllm_service' / (name + '_test.cpp') for name in [
        'control_plane/batch_credit', 'provider/provider_contract',
        'provider/engine_registry', 'provider/kv_route_planner',
        'common/public_http_error', 'http_service/chat_json_parser',
        'chat_template/jinja_chat_template']]
test_inputs.append(Path(__file__).resolve().parent / 'service_test_main.cpp')
test_objs = []
for inp in test_inputs:
    obj = 'tests/' + inp.name + '.o'
    flags = (test_cxx + ' -I' + str(src / 'third_party/minja/include') +
             ' -I' + str(cache / 'third_party/sentencepiece') +
             ' -I' + str(src / 'xllm_service/tokenizer/tokenizers'))
    cmd = f'{flags} -MD -MT {obj} -MF {obj}.d -o {obj} -c {inp}'
    add(obj, str(inp) + ' || generated', cmd, 'compiler')
    test_objs.append(obj)
test = 'tests/check_service'
gtest = '/workspace/xllm-deps/vcpkg_installed/x64-linux/lib/libgtest.a'
entry = 'xllm_service/CMakeFiles/xllm_master_serving.dir/master.cpp.o'
tlink = link.replace(entry, ' '.join(test_objs + [gtest, '-Wl,--start-group']))
tlink = tlink.replace(' -o ' + exe + ' ', ' -o ' + test + ' ')
tlink = tlink.removesuffix('&& :') + ' -Wl,--end-group'
add(test, ' '.join(test_objs + libs), tlink)
rules.append('default ' + exe)
(out / 'service-only.ninja').write_text('\n'.join(rules) + '\n')
print('Generated service graph:', len(protos), len(objects), len(libs))
