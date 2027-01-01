#pragma once

#include <krona/configuration/value.hpp>

#include <optional>
#include <set>
#include <vector>

namespace krona::configuration {

/// @brief Reads one table and records which of its immediate keys were selected.
/// @details find() and get() mark keys as read. read(), read_or() and section() use
///          those lookups. Copies track subsequent reads independently.
class Section {
public:
    /// @brief Lists immediate keys without marking any as read.
    /// @return Owned names, including arbitrary user-defined field names.
    [[nodiscard]] std::vector<std::string> keys() const;

    /// @brief Checks presence without marking a key as read.
    /// @param key Literal child name, including any dots.
    /// @return Whether the key occurs in this table.
    [[nodiscard]] bool contains(std::string_view key) const;

    /// @brief Reads an optional child.
    /// @param key Literal child name.
    /// @return A handle to the child or an empty optional only when absent.
    [[nodiscard]] std::optional<Value> find(std::string_view key);

    /// @brief Reads a required child or throws Error at the missing path.
    /// @param key Literal child name.
    /// @return A handle to the child.
    [[nodiscard]] Value get(std::string_view key);

    /// @brief Opens a required child table.
    /// @param key Literal child name.
    /// @return A section whose key checks apply only to that table.
    [[nodiscard]] Section section(std::string_view key);

    /// @brief Reads a required scalar.
    /// @tparam T Destination scalar type accepted by Value::as().
    /// @param key Literal child name.
    /// @return Converted value.
    template<class T>
    [[nodiscard]] T read(std::string_view key) {
        return get(key).as<T>();
    }

    /// @brief Reads a scalar with a typed default. Invalid input always raises an error.
    /// @tparam T Destination scalar type accepted by Value::as().
    /// @param key Literal child name.
    /// @param fallback Value to use if the key is missing.
    /// @return Converted value or the default.
    template<class T>
    [[nodiscard]] T read_or(std::string_view key, T fallback) {
        if (auto value = find(key)) return value->as<T>();
        return fallback;
    }

    /// @brief Reads a named choice or keeps the default if the key is absent.
    /// @tparam T Type of the selected option.
    /// @param key Literal child name.
    /// @param fallback Value used only when the key is absent.
    /// @param choices Accepted names and their values.
    /// @return The selected value.
    template<class T>
    [[nodiscard]] T choice_or(std::string_view key, T fallback,
                              std::initializer_list<std::pair<std::string_view, T>> choices) {
        if (auto value = find(key)) return value->choice<T>(choices);
        return fallback;
    }

    /// @brief Reads an optional table and rejects keys left unread by the reader.
    /// @tparam Reader Function called with the child section and the supplied arguments.
    /// @tparam Args Types of the arguments passed by reference.
    /// @param key Literal child name.
    /// @param reader Reads the entire child table. Take the section by reference.
    /// @param args Settings to update only if the table exists.
    template<class Reader, class... Args>
    void read_section(std::string_view key, Reader reader, Args&... args) {
        if (auto value = find(key)) {
            auto child = value->section();
            reader(child, args...);
            child.require_all_read();
        }
    }

    /// @brief Rejects unread direct keys. Call only when this decoder owns the whole table.
    void require_all_read() const;

    /// @brief Throws Error for a constraint involving several fields in this table.
    /// @param message Consumer-specific validation failure.
    [[noreturn]] void fail(std::string_view message) const;

private:
    friend class Value;

    /// @brief Opens a checked table.
    /// @param table Node of kind Table.
    explicit Section(Value table) : table_(std::move(table)) {}

    Value table_;                             ///< Read-only input shared with the parent document.
    std::set<std::string, std::less<>> read_; ///< Immediate keys selected through this section.
};

} // namespace krona::configuration
