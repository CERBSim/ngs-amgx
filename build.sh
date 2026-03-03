
# build dir for persistant rebuilds debug variant
CC=clang CXX=clang++ pip install --no-deps --no-build-isolation -vvv . --config-settings=build-dir=build --config-settings=cmake.verbose=true --config-settings=cmake.define.CMAKE_BUILD_TYPE=RelWithDebInfo

# nondebug variant
# pip install . --config-settings=build-dir=build