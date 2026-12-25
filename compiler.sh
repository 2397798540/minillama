cd /home/wmh/application/MiniLlama-CPP
rm -rf build
mkdir build && cd build
cmake .. 2>&1 | grep -i "arch\|cuda"
make -j
./minillama_main