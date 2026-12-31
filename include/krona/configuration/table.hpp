#pragma once

#include <krona/configuration/detail/state.hpp>
#include <krona/configuration/value.hpp>

#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace krona::configuration {

/// @brief A table in a parsed document. Copies share the tree and the record of consumed keys.
/// @details Compose readers on the same thread. The owner of a scope calls finish() after all readers.
class Table {
public:
    /// @brief Checks presence without consuming the supplied value.
    /// @param key Literal key in this table.
    /// @return Whether the key exists.
    [[nodiscard]] bool contains(std::string_view key) const { return probe(key) != nullptr; }

    /// @brief Checks whether a parameter supplies a string, for example a CSV path.
    /// @param key Literal key in this table.
    /// @return False for absent or non-string values. This probe does not consume the key.
    [[nodiscard]] bool is_string(std::string_view key) const {
        const auto* node = probe(key);
        return node && node->is_string();
    }

    /// @brief Reads a required value and marks it as consumed after successful conversion.
    /// @tparam T Scalar, std::array or std::vector, including nested arrays.
    /// @param key Literal key in this table.
    /// @return Owning value in the destination type.
    template<class T>
    [[nodiscard]] T required(std::string_view key) const {
        const auto& node = lookup(key);
        auto value = detail::Decoder<T>::read(node, detail::child_path(path_, key));
        consume(node);
        return value;
    }

    /// @brief Reads an optional parameter. A malformed value still raises an error.
    /// @tparam T Destination type supported by required().
    /// @param key Literal key in this table.
    /// @return Empty only when the key is absent.
    template<class T>
    [[nodiscard]] std::optional<T> optional(std::string_view key) const {
        if (!table_->contains(key)) return std::nullopt;
        return required<T>(key);
    }

    /// @brief Reads a supplied value or keeps the component's typed default.
    /// @tparam T Destination type supported by required().
    /// @param key Literal key in this table.
    /// @param fallback Default used only for an absent key.
    /// @return Supplied value or fallback.
    template<class T>
    [[nodiscard]] T value_or(std::string_view key, T fallback) const {
        return table_->contains(key) ? required<T>(key) : std::move(fallback);
    }

    /// @brief Accepts a string literal as a default and returns an owning string.
    /// @param key Literal key in this table.
    /// @param fallback Default used only for an absent key.
    /// @return Supplied string or a copy of the default.
    [[nodiscard]] std::string value_or(std::string_view key, const char* fallback) const {
        return value_or(key, std::string{fallback});
    }

    /// @brief Reads one required string from an exact set of choices.
    /// @tparam E Type selected by the component.
    /// @param key Literal key in this table.
    /// @param choices Supported names and their typed values.
    /// @return Value for the selected name.
    template<class E>
    [[nodiscard]] E choice(std::string_view key,
                           std::initializer_list<std::pair<std::string_view, E>> choices) const {
        const auto& node = lookup(key);
        const auto* text = node.as_string();
        if (!text) error(key, "expected a string");
        for (const auto& [name, value] : choices) {
            if (name == text->get()) {
                consume(node);
                return value;
            }
        }
        std::string message = "unsupported value '" + text->get() + "', expected one of";
        for (const auto& [name, value] : choices) message.append(" ").append(name);
        error(key, message);
    }

    /// @brief Selects an optional string choice using a component's typed default.
    /// @tparam E Type selected by the component.
    /// @param key Literal key in this table.
    /// @param fallback Default used only for an absent key.
    /// @param choices Supported names and their typed values.
    /// @return Selected value or fallback.
    template<class E>
    [[nodiscard]] E choice(std::string_view key, E fallback,
                           std::initializer_list<std::pair<std::string_view, E>> choices) const {
        return table_->contains(key) ? choice<E>(key, choices) : fallback;
    }

    /// @brief Opens a required child without consuming any of its fields.
    /// @param key Literal key in this table.
    /// @return Child sharing this document's state.
    [[nodiscard]] Table table(std::string_view key) const {
        const auto& node = lookup(key);
        if (!node.is_table()) error(key, "expected a table");
        consume(node);
        return Table(state_, *node.as_table(), detail::child_path(path_, key));
    }

    /// @brief Opens an optional child, distinguishing an empty table from an absent one.
    /// @param key Literal key in this table.
    /// @return Child handle or an empty optional.
    [[nodiscard]] std::optional<Table> optional_table(std::string_view key) const {
        if (!table_->contains(key)) return std::nullopt;
        return table(key);
    }

    /// @brief Opens a required array of tables in file order.
    /// @param key Literal key in this table.
    /// @return Indexed table handles sharing the parent document.
    [[nodiscard]] std::vector<Table> tables(std::string_view key) const {
        const auto& node = lookup(key);
        const auto* array = node.as_array();
        if (!array) error(key, "expected an array of tables");
        std::vector<Table> result;
        result.reserve(array->size());
        const auto path = detail::child_path(path_, key);
        for (std::size_t i = 0; i < array->size(); ++i) {
            const auto& item = (*array)[i];
            auto name = path + "[" + std::to_string(i) + "]";
            if (!item.is_table()) throw Error(detail::location(item.source(), name) + ": expected a table");
            result.push_back(Table(state_, *item.as_table(), std::move(name)));
        }
        consume(node);
        return result;
    }

    /// @brief Reports a component-specific violation at a supplied or missing key.
    /// @param key Literal key in this table.
    /// @param message Reason for rejecting the parameter.
    [[noreturn]] void error(std::string_view key, std::string_view message) const {
        const auto* node = table_->get(key);
        const auto& region = node ? node->source() : table_->source();
        throw Error(detail::location(region, detail::child_path(path_, key)) + ": " + std::string{message});
    }

    /// @brief Checks a component-specific condition without consuming any key.
    /// @param key Parameter associated with the violation.
    /// @param condition Required condition.
    /// @param message Explanation when the condition fails.
    void require(std::string_view key, bool condition, std::string_view message) const {
        if (!condition) error(key, message);
    }

    /// @brief Rejects every unknown or unused parameter in this subtree only.
    void finish() const { state_->finish(*table_, path_); }

    /// @brief Checks this scope while leaving a named child table to independent readers.
    /// @details The child, when present, must be a table. A later finish() still checks its contents.
    /// @param key Direct child table owned by other readers.
    void finish_except(std::string_view key) const {
        const auto delegated = optional_table(key);
        state_->finish(*table_, path_, delegated ? delegated->table_ : nullptr);
    }

private:
    friend class Document;

    /// @brief Binds a table to its owning tree.
    /// @param state Shared tree and usage record.
    /// @param table Table within that tree.
    /// @param path Qualified name for diagnostics.
    Table(std::shared_ptr<detail::State> state, const toml::table& table, std::string path)
        : state_(std::move(state)), table_(&table), path_(std::move(path)) {}

    /// @brief Records inspection without downgrading a completed read.
    /// @param key Literal key in this table.
    /// @return Borrowed node or null.
    [[nodiscard]] const toml::node* probe(std::string_view key) const {
        const auto* node = table_->get(key);
        if (node) state_->access.try_emplace(node, detail::Access::Inspected);
        return node;
    }

    /// @brief Locates a required entry and reports missing keys at the parent.
    /// @param key Literal key in this table.
    /// @return Borrowed node to decode.
    [[nodiscard]] const toml::node& lookup(std::string_view key) const {
        const auto* node = probe(key);
        if (!node) error(key, "missing required parameter");
        return *node;
    }

    /// @brief Records a successful read or table traversal.
    /// @param node Node from this document.
    void consume(const toml::node& node) const { state_->access[&node] = detail::Access::Read; }

    std::shared_ptr<detail::State> state_; ///< Keeps all nodes alive across copies.
    const toml::table* table_;             ///< Current table in the immutable tree.
    std::string path_;                     ///< Qualified path from the document root.
};

} // namespace krona::configuration
