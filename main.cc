#include "hedgehog/hedgehog.h"

using Float = float;

template<typename T>
using Array2D = std::vector<std::vector<T>>;

constexpr auto IdA = 'A';
constexpr auto IdB = 'B';
constexpr auto IdC = 'C';
constexpr auto IdP = 'P';

namespace {
  template<char Id>
  struct MatrixTile: public hh::ManagedMemory {
    size_t             tileSize = {};
    size_t             rowIdx   = {};
    size_t             colIdx   = {};
    std::vector<Float> data     = {};

    explicit MatrixTile(const size_t r, const size_t c, const size_t t):
      tileSize(t), rowIdx(r), colIdx(c) {
      data.resize(tileSize*tileSize);
    }

    explicit MatrixTile(const size_t r, const size_t c, const size_t t, const Float val):
      tileSize(t), rowIdx(r), colIdx(c) {
      data.resize(tileSize*tileSize, val);
    }

    void postProcess() override {}

    bool canBeRecycled() override { return true; }

    void clean() override {
      std::fill_n(data.data(), data.size(), Float{0});
    }

    void preProcess() override {}
  };

  template<char Id>
  struct Matrix {
    using Tile = MatrixTile<Id>;
    Array2D<std::shared_ptr<Tile>> tiles;

    explicit Matrix(const size_t rows, const size_t cols, const size_t tileSize, const Float val = 0) {
      tiles.resize(rows, std::vector<std::shared_ptr<Tile>>(cols, nullptr));
      for(size_t row = 0; row < rows; ++row) {
        for(size_t col = 0; col < cols; ++col) {
          tiles[row][col] = std::make_shared<Tile>(row, col, tileSize, val);
        }
      }
    }

    [[nodiscard]] auto numRows() const {
      return tiles.size();
    }

    [[nodiscard]] auto numCols() const {
      return tiles[0].size();
    }
  };
}

using MatrixA = Matrix<IdA>;
using MatrixB = Matrix<IdB>;
using MatrixC = Matrix<IdC>;

using TileA = MatrixTile<IdA>;
using TileB = MatrixTile<IdB>;
using TileC = MatrixTile<IdC>;
using TileP = MatrixTile<IdP>;

using DupletAB  = std::tuple<std::shared_ptr<TileA>, std::shared_ptr<TileB>>;
using DupletCP  = std::tuple<std::shared_ptr<TileC>, std::shared_ptr<TileP>>;

namespace hh::tool {
  template<>
  [[nodiscard]] constexpr auto typeToStr<TileA>() {
    return std::string{"TileA"};
  }

  template<>
  [[nodiscard]] constexpr auto typeToStr<TileB>() {
    return std::string{"TileB"};
  }

  template<>
  [[nodiscard]] constexpr auto typeToStr<TileC>() {
    return std::string{"TileC"};
  }

  template<>
  [[nodiscard]] constexpr auto typeToStr<TileP>() {
    return std::string{"TileP"};
  }

  template<>
  [[nodiscard]] constexpr auto typeToStr<DupletAB>() {
    return std::string{"(TileA, TileB)"};
  }

  template<>
  [[nodiscard]] constexpr auto typeToStr<DupletCP>() {
    return std::string{"(TileC, TileP)"};
  }

  template<>
  [[nodiscard]] constexpr auto typeToStr<MatrixA>() {
    return std::string{"MatrixA"};
  }

  template<>
  [[nodiscard]] constexpr auto typeToStr<MatrixB>() {
    return std::string{"MatrixB"};
  }

  template<>
  [[nodiscard]] constexpr auto typeToStr<MatrixC>() {
    return std::string{"MatrixC"};
  }
}

namespace {
  class Sm1Task: public hh::AbstractTask<2, MatrixA, MatrixB, DupletAB> {
  public:
    explicit Sm1Task(): AbstractTask("Sm1Task", 1, false) {}

    void execute(const std::shared_ptr<MatrixA> matrixA) override {
      matrixA_ = matrixA;
      execute();
    }

    void execute(const std::shared_ptr<MatrixB> matrixB) override {
      matrixB_ = matrixB;
      execute();
    }

  private:
    void execute() {
      if(matrixA_ == nullptr or matrixB_ == nullptr) return;

      for(size_t kt = 0; kt < matrixA_->numCols(); ++kt) {
        for(size_t mt = 0; mt < matrixA_->numRows(); ++mt) {
          for(size_t nt = 0; nt < matrixB_->numCols(); ++nt) {
            this->addResult(std::make_shared<DupletAB>(
              matrixA_->tiles[mt][kt],
              matrixB_->tiles[kt][nt]
            ));
          }
        }
      }
      matrixA_ = nullptr;
      matrixB_ = nullptr;
    }

    std::shared_ptr<MatrixA> matrixA_ = nullptr;
    std::shared_ptr<MatrixB> matrixB_ = nullptr;
  };

  class Sm2Task: public hh::AbstractTask<3, MatrixC, TileP, TileC, DupletCP, TileC> {
  public:
    explicit Sm2Task(const size_t KT): AbstractTask("Sm2Task", 1, false), KT_(KT) {}

    void execute(const std::shared_ptr<MatrixC> matrixC) override {
      matrixC_ = matrixC;
      ttl_.store(static_cast<int32_t>(matrixC_->numRows() * matrixC_->numCols() * KT_));
      tileTtl_.resize(matrixC_->numRows(), std::vector(matrixC_->numCols(), static_cast<int32_t>(KT_)));

      for(auto it = tilePs_.begin(); it != tilePs_.end();) {
        const auto tileP  = *it;
        const auto rowIdx = tileP->rowIdx;
        const auto colIdx = tileP->colIdx;

        if(const auto tileC = matrixC_->tiles[rowIdx][colIdx]) {
          this->addResult(std::make_shared<DupletCP>(tileC, tileP));
          matrixC_->tiles[rowIdx][colIdx] = nullptr;
          it = tilePs_.erase(it);
        }
        else {
          ++it;
        }
      }
    }

    void execute(std::shared_ptr<TileP> tileP) override {
      if(matrixC_ == nullptr) {
        tilePs_.emplace_back(tileP);
        return;
      }

      const auto rowIdx = tileP->rowIdx;
      const auto colIdx = tileP->colIdx;

      if(auto tileC = matrixC_->tiles[rowIdx][colIdx]) {
        this->addResult(std::make_shared<DupletCP>(tileC, tileP));
        matrixC_->tiles[rowIdx][colIdx] = nullptr;
      }
      else {
        tilePs_.emplace_back(tileP);
      }
    }

    void execute(std::shared_ptr<TileC> tileC) override {
      const auto rowIdx = tileC->rowIdx;
      const auto colIdx = tileC->colIdx;

      matrixC_->tiles[rowIdx][colIdx] = tileC;
      ttl_.fetch_sub(1);
      if(--tileTtl_[rowIdx][colIdx] == 0) {
        this->addResult(tileC);
        return;
      }

      for(auto it = tilePs_.begin(); it != tilePs_.end(); ++it) {
        if(auto tileP = *it; tileP->rowIdx == rowIdx and tileP->colIdx == colIdx) {
          this->addResult(std::make_shared<DupletCP>(tileC, tileP));
          tilePs_.erase(it);
          matrixC_->tiles[rowIdx][colIdx] = nullptr;
          return;
        }
      }
    }

    [[nodiscard]] bool canTerminate() const override {
      return ttl_.load() <= 0;
    }

  private:
    size_t                              KT_      = 0;
    std::shared_ptr<MatrixC>            matrixC_ = nullptr;
    std::atomic<int32_t>                ttl_     = {1};
    std::vector<std::shared_ptr<TileP>> tilePs_  = {};
    Array2D<int32_t>                    tileTtl_ = {};
  };
}

template<char Id>
[[maybe_unused]] static void printMatrix(const std::shared_ptr<Matrix<Id>> &matrix) {
  const auto &tiles = matrix->tiles;
  const auto tileSize = tiles[0][0]->tileSize;
  for(size_t it = 0; it < matrix->numRows(); ++it) {
    for(size_t i = 0; i < tileSize; ++i) {
      for(size_t jt = 0; jt < matrix->numCols(); ++jt) {
        const auto &tile = tiles[it][jt];
        for(size_t j = 0; j < tileSize; ++j) {
          std::printf("%f ", tile->data[i*tileSize + j]);
        }
      }
      std::printf("\n");
    }
  }
}

int main() {
  constexpr size_t M  = 4*1024;
  constexpr size_t K  = 4*1024;
  constexpr size_t N  = 4*1024;
  constexpr size_t T  = 512;
  constexpr size_t MT = (M+T-1)/T;
  constexpr size_t KT = (K+T-1)/T;
  constexpr size_t NT = (N+T-1)/T;

  constexpr size_t productThreads = 16;

  const auto matrixA = std::make_shared<MatrixA>(MT, KT, T, Float{1});
  const auto matrixB = std::make_shared<MatrixB>(KT, NT, T, Float{1});
  const auto matrixC = std::make_shared<MatrixC>(MT, NT, T, Float{1});

  const auto sm1Task      = std::make_shared<Sm1Task>();
  const auto sm2Task      = std::make_shared<Sm2Task>(KT);
  const auto productTask  = std::make_shared<hh::LambdaTask<1, DupletAB, TileP>>("ProductTask", productThreads, false);
  const auto additionTask = std::make_shared<hh::LambdaTask<1, DupletCP, TileC>>("AdditionTask", 1, false);

  // TODO: check memory wait times in the profile
  // const auto mm = std::make_shared<hh::StaticMemoryManager<MatrixTile<IdP>, size_t, size_t, size_t, Float>>(productThreads/2, size_t{0}, size_t{0}, T, Float{0});
  // TODO: oversubscribe tiles to measure the overhead of just the profiler while using nsys vs hh's custom nvtx implementation
  const auto mm = std::make_shared<hh::StaticMemoryManager<MatrixTile<IdP>, size_t, size_t, size_t, Float>>(productThreads+4, size_t{0}, size_t{0}, T, Float{0});
  productTask->connectMemoryManager(mm);
  productTask->setLambda<DupletAB>([](const auto &dupletAB, auto self) {
    auto [tileA, tileB] = *dupletAB;
    auto tileP = std::dynamic_pointer_cast<TileP>(self.getManagedMemory());

    auto &dataA = tileA->data;
    auto &dataB = tileB->data;
    auto &dataP = tileP->data;
    const auto tileSize = tileA->tileSize;
    for(size_t i = 0; i < tileSize; ++i) {
      for(size_t j = 0; j < tileSize; ++j) {
        for(size_t k = 0; k < tileSize; ++k) {
          dataP[j*tileSize + i] += dataA[i*tileSize + k]*dataB[k*tileSize + j];
        }
      }
    }
    self.addResult(tileP);
  });

  additionTask->setLambda<DupletCP>([](const auto &dupletCP, auto self) {
    auto [tileC, tileP] = *dupletCP;
    auto       &dataC   = tileC->data;
    const auto &dataP   = tileP->data;
    for(size_t i = 0; i < tileC->data.size(); ++i) {
      dataC[i] += dataP[i];
    }
    self.addResult(tileC);
    tileP->returnToMemoryManager();
  });

  auto graph = hh::Graph<3, MatrixA, MatrixB, MatrixC, TileC>("MatrixMultiplication");
  graph.inputs(sm1Task);
  graph.inputs(sm2Task);
  graph.edges(sm1Task, productTask);
  graph.edges(productTask, sm2Task);
  graph.edges(sm2Task, additionTask);
  graph.edges(additionTask, sm2Task);
  graph.outputs(sm2Task);
  graph.executeGraph();

  graph.pushData(matrixC);
  graph.pushData(matrixA);
  graph.pushData(matrixB);
  graph.finishPushingData();

  graph.waitForTermination();
  graph.createDotFile("mm.dot", hh::ColorScheme::EXECUTION, hh::StructureOptions::QUEUE);
  // printMatrix(matrixC);

  return 0;
}