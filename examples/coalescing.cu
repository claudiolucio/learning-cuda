#include "copy.cuh"
#include <iostream>

int main() try {
  CopyLab lab;
  for (bool column : {false, true}) {
    lab.reset();
    lab.launch(column);
    finish_kernel();
    lab.verify();
    std::cout << (column ? "column" : "row") << " stride=" << (column ? side : 1) << " PASS\n";
  }
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
