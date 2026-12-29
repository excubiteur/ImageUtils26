import std;
import ImageUtils26;

int main() {
  using namespace ImageUtils26;
  const Size size{Width{4}, Height{2}};
  std::println("{}x{}", size.width.value, size.height.value);
}
